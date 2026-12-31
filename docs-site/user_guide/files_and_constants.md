# Files, constants and coordinates for plots

## Files

`mojolearn.io` reads and writes the files of `scipy.io` under SciPy's names, without another library and in every language.

| Format | Names |
|---|---|
| Matrix Market | `io.mmread`, `io.mminfo`, `io.mmwrite` |
| MATLAB, versions 4 and 5 to 7.3 (written: 4 and 5) | `io.loadmat`, `io.whosmat`, `io.savemat` |
| WAV sound | `io.wavfile.read`, `io.wavfile.write` |
| ARFF | `io.arff.loadarff`, `io.arff.savearff` |
| IDL .sav, packed or not | `io.readsav` |
| Fortran unformatted sequential files | `io.FortranFile`, `io.fortran_write` |
| Harwell-Boeing | `io.hb_read`, `io.hb_write` |
| netCDF, classic formats | `io.netcdf_file`, `io.netcdf_write` |

```python
import numpy as np
from mojolearn import io

io.savemat('run.mat', {'x': np.eye(2), 'fit.coef': np.array([1.0, 2.0])})
run = io.loadmat('run.mat')
run['x']                 # the array
run['fit']['coef']       # a struct is a mapping of its fields

A = io.mmread('matrix.mtx')                  # a sparse matrix from a coordinate file
rate, sound = io.wavfile.read('sound.wav')
data, meta = io.arff.loadarff('iris.arff')   # columns by their names
```

A reader takes the file's bytes in the place of its path, as `content=`; a writer given `None` for the path returns the bytes. A MATLAB cell
array comes as a list of its rows, a character array as a list of texts. The same arrays give the same bytes: no date is written.

## Constants

`mojolearn.constants` has the named constants of `scipy.constants` (`c`, `h`, `inch`, `eV`, ...) and the 2022 CODATA recommended values.

```python
from mojolearn import constants

constants.c                                          # 299792458.0
constants.physical_constants['proton mass']          # value, unit, uncertainty
constants.find('boltzmann')                          # the names that hold a text
constants.convert_temperature([-40, 40], 'C', 'K')
constants.lambda2nu(500e-9)
```

`convert_temperature`, `lambda2nu` and `nu2lambda` have gradients in a session.

## Coordinates for plots

Mojolearn draws nothing. The functions below return what a drawing needs, for a plotting library of your own.

```python
from mojolearn import inspection, spatial

v = spatial.Voronoi(points)
lines = spatial.voronoi_plot_2d(points, v.vertices, v.ridge_points, v.ridge_vertices, v.ridge_indptr)

xx0, xx1, grid = inspection.decision_boundary_grid(X, grid_resolution=200)
z = model.predict(grid).reshape(200, 200)
```

`spatial.delaunay_plot_2d` and `spatial.convex_hull_plot_2d` do the same for a triangulation and a hull, and
`cluster.hierarchy.dendrogram` for a linkage. The three functions of `spatial` and the grid have gradients in a session. The curves are `metrics.roc_curve`, `metrics.precision_recall_curve`,
`metrics.det_curve`, `calibration.calibration_curve`, `inspection.partial_dependence`, `model_selection.learning_curve` and
`model_selection.validation_curve`.
