# Fourier and spherical harmonic transforms

`mojolearn.fft` has the discrete Fourier transforms under the names and parameters of `numpy.fft`, and
the real spherical harmonic transforms of `torch-harmonics`.

| Use | Names |
|---|---|
| Complex transforms | `fft`, `ifft`, `fft2`, `ifft2`, `fftn`, `ifftn` |
| Real input or real output | `rfft`, `irfft`, `rfft2`, `irfft2`, `rfftn`, `irfftn`, `hfft`, `ihfft` |
| Frequencies and reordering | `fftfreq`, `rfftfreq`, `fftshift`, `ifftshift` |
| Spherical harmonics | `RealSHT`, `InverseRealSHT`, `RealVectorSHT`, `InverseRealVectorSHT` |

## Fourier transforms

```python
import numpy as np
from mojolearn import fft

x = np.random.default_rng(0).standard_normal((4, 12)).astype(np.float32)

spectrum = np.asarray(fft.rfft(x))           # one transform per row, along the last axis
back = np.asarray(fft.irfft(spectrum, n=12))
freqs = np.asarray(fft.rfftfreq(12, d=0.1))
```

`n=` (or `s=`) crops or zero-pads, `axis=` (or `axes=`) chooses the axes, and `norm=` is `"backward"`,
`"ortho"` or `"forward"`, as in NumPy. Every length is supported. All rows and all other axes of a
transform run at once.

The computation is float32: complex results are complex64 and real results float32. A complex result
is a `mojolearn.Array` that `numpy.asarray` views as complex64 without a copy. With `pairs=True` a
transform takes and returns real arrays whose last axis of length 2 holds the real and imaginary parts.

## Spherical harmonic transforms

`RealSHT` maps a field on a latitude-longitude grid to its spherical harmonic coefficients, and
`InverseRealSHT` maps coefficients back to the grid, on an equiangular or a Gauss-Legendre grid.

```python
sht = fft.RealSHT(16, 32, grid="legendre-gauss")
isht = fft.InverseRealSHT(16, 32, grid="legendre-gauss")

field = np.random.default_rng(0).standard_normal((16, 32)).astype(np.float32)
coeffs = np.asarray(sht(field))
smooth = np.asarray(isht(coeffs))
```

`RealVectorSHT` and `InverseRealVectorSHT` do the same for tangent vector fields, with spheroidal and
toroidal coefficients.

The `AFNO2D` layer, which mixes tokens in the Fourier domain, is on
[Neural networks](neural_networks.md).

## Devices and reproducibility

Every function takes `device=None`, `"gpu"` or `"cpu"`. In `identical` mode, Mojolearn returns the same
bits on Apple, NVIDIA and AMD GPUs. Results agree with `numpy.fft` to float32 rounding.
