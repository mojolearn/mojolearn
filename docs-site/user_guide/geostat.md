# Geostatistics

Geostatistics predicts a quantity measured at scattered points (rainfall, ore grade, soil moisture) at
places where it was not measured. The work has three steps: estimate the empirical variogram of the
measurements, fit a variogram model to it, and krige. The variogram functions follow GSTools, the kriging
classes PyKrige.

| Step | Use |
|---|---|
| Empirical variogram | `vario_estimate`, with bins from `standard_bins` |
| A model of the variogram | `VariogramModel`: `fit`, `variogram`, `covariance` |
| Kriging in the plane | `OrdinaryKriging`, `SimpleKriging` (a known mean), `UniversalKriging` (drift terms) |
| Kriging in space | `OrdinaryKriging3D` |

## Empirical variogram

`vario_estimate(pos, field, bin_edges)` takes the positions as one row per dimension, the value at each
position and the edges of the distance bins. It returns the centre of each bin and the semivariance of the
pairs of points whose distance falls in it.

```python
import numpy as np
import mojolearn

pos = np.array([[0.0, 1.0, 2.0, 3.0]])     # four points on a line
field = np.array([0.0, 1.0, 0.0, 1.0])
bin_edges = np.array([0.5, 1.5, 2.5])

bin_center, gamma, counts = mojolearn.vario_estimate(pos, field, bin_edges, return_counts=True)
print(bin_center)   # [1. 2.]
print(gamma)        # [0.5 0. ]
print(counts)       # 3 pairs in the first bin, 2 in the second
```

Three pairs of points are one unit apart and differ by 1 (semivariance 0.5); two pairs are two units apart
and are equal (semivariance 0). `estimator="cressie"` gives the robust Cressie-Hawkins estimate, and
`direction=` or `angles=` a directional variogram.

## Fit a model and krige

```python
model = mojolearn.VariogramModel(model="spherical").fit(bin_center, gamma)

kriging = mojolearn.OrdinaryKriging(x, y, z, variogram_model="spherical")
z_grid, variance = kriging.execute("grid", grid_x, grid_y)
```

`x`, `y` and `z` are the coordinates and values of the measurements. `execute` takes PyKrige's styles:
`"grid"` for every combination of `grid_x` and `grid_y`, `"points"` for paired coordinates. It returns the
predictions and the kriging variance.
