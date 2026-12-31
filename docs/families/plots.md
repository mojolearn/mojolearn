# The coordinates of pictures (`plots/`)

What a drawing function computes before it draws, as arrays. Nothing is drawn. Schema:
`src/core/schema/functions/spatial_plots.json`, `inspection_grid.json`; table `mojolearn.plots.functions.v1`; unit `plots`.

| Function | What it answers |
|---|---|
| `spatial.delaunay_plot_2d` | the edges of a triangulation, each once, and the picture's limits |
| `spatial.convex_hull_plot_2d` | the sides of a hull and the limits |
| `spatial.voronoi_plot_2d` | the ridges between two vertices, those that go to infinity cut outside the picture, and the limits |
| `inspection.decision_boundary_grid` | the grid at which a decision boundary over two features is drawn |

Where the computation of the other drawing functions is:

| Drawn by | Computed by |
|---|---|
| `cluster.hierarchy.dendrogram` | itself (`no_plot=True`) |
| `stats.probplot`, `boxcox_normplot`, `yeojohnson_normplot`, `ppcc_plot` | themselves (`plot=None`) |
| `CalibrationDisplay` | `calibration.calibration_curve` |
| `RocCurveDisplay`, `DetCurveDisplay`, `PrecisionRecallDisplay` | `metrics.roc_curve`, `det_curve`, `precision_recall_curve` |
| `ConfusionMatrixDisplay` | `metrics.confusion_matrix` |
| `PartialDependenceDisplay` | `inspection.partial_dependence` |
| `LearningCurveDisplay`, `ValidationCurveDisplay` | `model_selection.learning_curve`, `validation_curve` |
| `PredictionErrorDisplay` | nothing to compute: it draws the targets against the predictions, or their difference |

The arithmetic is binary64 in a stated order on the host of every column: a picture's coordinates go to a plotting library.
