# Fourier and spherical harmonic transforms

`mojolearn.fft` has the discrete Fourier transforms under the names and parameters of `numpy.fft`, and
the real spherical harmonic transforms of `torch-harmonics`.

| Use | Names |
|---|---|
| Complex transforms | `fft`, `ifft`, `fft2`, `ifft2`, `fftn`, `ifftn` |
| Real input or real output | `rfft`, `irfft`, `rfft2`, `irfft2`, `rfftn`, `irfftn`, `hfft`, `ihfft`, `hfft2`, `ihfft2`, `hfftn`, `ihfftn` |
| Cosine and sine transforms, types 1 to 4 | `dct`, `idct`, `dctn`, `idctn`, `dst`, `idst`, `dstn`, `idstn` |
| Fast Hankel transform | `fht`, `ifht`, `fhtoffset` |
| Frequencies, reordering and lengths | `fftfreq`, `rfftfreq`, `fftshift`, `ifftshift`, `next_fast_len`, `prev_fast_len` |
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

## Cosine, sine and Hankel transforms

`dct` and `dst`, their inverses and their forms over several axes follow `scipy.fft`: `type=` is 1, 2, 3 or 4,
`norm=` scales as in the Fourier transforms, and `orthogonalize=` makes the transform's matrix orthogonal. A complex
input has its real and imaginary parts transformed apart.

```python
coefs = np.asarray(fft.dct(x, norm="ortho"))
same = np.asarray(fft.idct(coefs, norm="ortho"))
```

`fht` and `ifht` are the fast Hankel transform on a logarithmic grid, and `fhtoffset` gives the grid's offset with
the least ringing. `next_fast_len` and `prev_fast_len` give the nearest lengths with no prime factor above 11, or
above 5 with `real=True`; the lengths of `real=True` are the ones this library transforms fastest.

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
bits on Apple, NVIDIA and AMD GPUs. Results agree with `numpy.fft` to float32 rounding. The
cosine and sine transforms state their error: as a root mean square over a line, at most `(4 log2(L) + 6) eps` of the
line's own, with `eps = 2**-23` and `L` the length of the transform inside (`n` for the usual type 2), or
`(6 log2(L) + 24) eps` when `L` has a prime factor above 5.
