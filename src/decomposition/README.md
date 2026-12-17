# Decomposition

GPU PCA and dense SVD primitives derived from RAFT.

The implementation uses explicit eigensolver and sign conventions so equivalent mathematical
factorizations do not masquerade as bitwise-identical outputs.tsv` defines the supported boundary.

## Verify

```bash
mojo run -I src -I . src/decomposition/pca_main.mojo
```

Wide matrices, repeated singular values, and sign canonicalization are the highest-value fixtures.
