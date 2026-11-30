# Molecular fingerprints

Molecular fingerprints are bit vectors, one bit per substructure, and molecules are compared by the
Tanimoto (Jaccard) similarity of their bits. The functions on this page take fingerprints packed eight
bits to a byte, as `numpy.packbits(bits, axis=1)` returns them for an RDKit or any other fingerprint
matrix, and the Gaussian process kernels use the same similarity.

| Use | Names |
|---|---|
| Similarity matrix of packed fingerprints | `tanimoto_similarity`, `minmax_similarity` |
| Distance matrix (one minus the similarity) | `fingerprint_distances` |
| All pairs within a distance, as a sparse graph | `fingerprint_radius_neighbors_graph` |
| Gaussian process kernels | `TanimotoKernel`, `MinMaxKernel` |

## Similarity and distance

```python
import numpy as np
import mojolearn

bits = np.random.default_rng(0).random((500, 2048)) < 0.05
fps = np.packbits(bits, axis=1)

S = mojolearn.tanimoto_similarity(fps)              # (500, 500)
D = mojolearn.fingerprint_distances(fps[:10], fps)  # (10, 500), metric="tanimoto"
```

`minmax_similarity` is the MinMax similarity of count fingerprints. `fingerprint_distances` takes
`metric="tanimoto"` (also called `"jaccard"`) or `"minmax"`. Two rows with no bit set have similarity 1.

The similarity matrix is also a kernel: pass it to `SVC(kernel="precomputed")`.

## Neighbors within a distance

```python
G = mojolearn.fingerprint_radius_neighbors_graph(fps, radius=0.6)
print(G.indptr[:5], G.indices[:5], G.data[:5])     # CSR arrays: columns ascending in each row
```

The graph is what clustering and diversity picking start from.

## Gaussian processes on fingerprints

```python
bits = (np.random.default_rng(0).random((64, 256)) < 0.1).astype(np.float32)
y = bits[:, :16].sum(axis=1)

kernel = mojolearn.TanimotoKernel(1.0) + mojolearn.WhiteKernel(0.01)
model = mojolearn.GaussianProcessRegressor(kernel).fit(bits, y)
mean, std = model.predict(bits[:5], return_std=True)
```

`TanimotoKernel` is GAUCHE's Tanimoto kernel with a variance; `MinMaxKernel` is the MinMax kernel of
count fingerprints. When every kernel that reads features is a `TanimotoKernel`, the model also takes
packed rows (`numpy.packbits` output) and reads them as their bits. Both kernels work with
`GaussianProcessClassifier` as well.

## Reproducibility

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. See
[Numeric modes](numeric_modes.md).
