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

## Where each runs

The grid of a decision boundary goes to an estimator, so it is made on the device (`grid.mojo`) and stays where X is. The three
pictures' lines are laid out on the CPU on every column, and a GPU library says so in a notice: a triangulation's edges are put in
order and counted before the answer has a size, a hull has a few sides that a plotting library reads on the host, and how many of a
diagram's ridges end and how many do not follows from the values. The arithmetic is binary64 in a stated order on both.

## Gradients (`rules_plots.mojo`)

Each rule is the function's own formula. A segment moves with the points or vertices it joins, the limits with the points at the box's
sides, an open ridge's far end with its vertex, its two points and the box, a point of the grid with the least and the greatest row.
Which points are joined stands. An open ridge whose middle lies level with the points' mean has no derivative and is refused in words.
