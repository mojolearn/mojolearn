# Native checks

checks: 5  passed: 2  failed: 2  missing: 1

- source: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa

| check | rc | seconds | cases | failed cases | first error |
|---|---|---|---|---|---|
| spectral_embed | 1 | 12 | 8 | 1 | FAIL test_eigs: values differ \| at 3 |
| umap_layout | 124 | 12 | 8 | 1 | TIMEOUT (per-task limit) |
| gbdt_fit | 0 | 12 | 8 | 0 |  |
| pca_fit | 0 | 12 | 8 | 0 |  |
| trees_predict | MISSING |  |  |  | no result file (the build failed, or the shard died or never ran it) |
