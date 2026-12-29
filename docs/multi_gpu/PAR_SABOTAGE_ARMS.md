# The multi-device fault arms: one per cooperative partition

A multi-device driver cuts its work into owners' ranges and merges what they return. Each arm below is a patch that
makes every owner above rank 0 read one position off while the lengths, the allocations, the checks and the
destination of the result keep the true range. The owner therefore computes a complete, well-formed, wrong answer, which
only the verify test can see. No product file holds a fault: the arms are rows of
`tools/identity_lanes/coverage_sabotage.tsv` and their patches lie under each family's `sabotage/` directory.

What sees them is the verify's multi-driver check (`src/core/verify_run.mojo`): every multi-device test again with
two ranks on one GPU, which must give the one-device bits. A one-device run has only rank 0, so an arm moves nothing there;
a test that moves names the partition, not the second device.

| partition | arm | verify test |
|---|---|---|
| boosting, histogram and pointwise searchers | `w1084b-owner-group-early` | `distributed.driver_boosting`, `identity.w1084b.pointwise-searcher-devices` |
| isolation forest (the draw stream of an owner's first tree) | `w1084b-iforest-owner-stream-early` | `distributed.driver_isolation_forest` |
| Gram matrix | `w1084c-gram-owner-row-early` | `distributed.driver_gram_tsvd` |
| moments of the least-squares fits | `w1084ea-moments-owner-row-early` | `distributed.driver_gram_ridge` |
| tall QR | `w1084c-tsqr-owner-row-late` | `distributed.driver_tsqr_ols` |
| QR panel | `w1084c-qr-panel-owner-row-early` | `distributed.driver_qr_pca_full` |
| coordinate descent's dot products | `w1084c-dot-owner-value-early` | `distributed.driver_coordinate_descent` |
| Cholesky trailing product and solve | `w1084c-chol-trailing-owner-row-early`, `w1084c-chol-solve-owner-column-early` | `distributed.driver_cholesky`, `distributed.driver_cholesky_solve` |
| kernel matrix (SVM, kernel ridge, Nystroem) | `w1084ea-kernel-owner-row-early` | `distributed.driver_svm`, `distributed.driver_svm_predict` |
| neighbors | `w1084ea-knn-owner-row-early` | `distributed.driver_umap_transform` |
| pairwise distances of the linkage | `w1084ea-pairwise-owner-row-early` | `distributed.driver_graph_single` |
| HDBSCAN's metric table | `w1012a-hdbscan-table-owner-row-early` | `distributed.driver_hdbscan_metric` |
| DBSCAN, brute force and ball cover | `w1084ea-dbscan-owner-row-early`, `w1084ea-dbscan-cover-owner-row-early` | `identity.w1084ea.dbscan-brute-devices`, `identity.w1084ea.dbscan-cover-devices` |
| k-means | `w1084ea-kmeans-owner-row-early` | `distributed.driver_kmeans` |
| logistic gradient | `w1084ea-gradient-owner-column-early` | `distributed.driver_logistic`, `distributed.driver_logistic_binary` |
| Gaussian process | `w1084-gp-owner-row-early` | `distributed.driver_gaussian_process`, `distributed.driver_gaussian_process_predict` |
| Gaussian mixture | `w1084-gmm-owner-row-early` | `distributed.driver_gaussian_mixture`, `distributed.driver_gaussian_mixture_predict` |
| resampling | `w1084-resample-owner-one-late` | `distributed.driver_bootstrap`, `distributed.driver_permutation_test`, `distributed.driver_monte_carlo` |
| forest inference pool | `w1084ea-forest-pool-owner-leaf-early` | `identity.w1084ea.forest-groves-devices` |
| ranges a driver cuts itself (forest trees, scaler columns) | `w1084-owner-reads-one-early` | `distributed.driver_forest`, `distributed.driver_scaler_fit` |
| byte language model's pooled reduction | `w1084d-byte-pool-owner-column-early` | `identity.w1084d.lm-trainer-devices.pooled-step` |

The isolation forest's arm is the one that is not a row offset: an owner's first tree is only the base of its draw
stream (every buffer is indexed by the owner's own tree number), so the whole owner's trees change.

Run at the release only:

```sh
python3 tools/ops/native_fault_runner.py --checks tools/identity_lanes/coverage_sabotage.tsv --column gpu --rows owner-
```

The build defines and the driver switch these patches replaced, and how they were watched on two devices, are in git at
`7a341c3efd:docs/multi_gpu/PAR_SABOTAGE_ARMS.md`.
