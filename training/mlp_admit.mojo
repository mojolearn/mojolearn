# SPDX-License-Identifier: Apache-2.0
"""THE MLP FAMILY'S INPUT ADMISSION IN CORE (lane fam1-g, 2026-12-06): the data checks the public MLPRegressor /
MLPClassifier door makes before the member call (bindings/member_mlp_boundary_door.mojo), with the door's words, so
a C, R or Mojo caller reaching the member (training/mlp_member.mojo FIT) is refused as a Python caller is. The door
keeps its own copy until the generated Python adapter replaces it (AGENTS.md "The order"); its check runs first, so
the Python surface is unchanged.

  mlp_admit_fit(x_rows, x_cols, y_rows, y_cols)
      bindings/member_mlp_boundary_door.mojo:639-640 `_mlp_public_fit`: X and y with the same nonzero sample count
      and nonempty feature / output axes (the door's one sentence for the four conditions).
  mlp_admit_classes(classes)
      bindings/member_mlp_boundary_door.mojo:865-866 `xseq_mlp`: a classifier fit needs two classes.

Cost: a few integer compares once per FIT / PARTIAL_FIT, outside every loop. Python-free.
"""


comptime MLP_ADMIT_SHAPE_TEXT: StaticString = (
    "ValueError: X and y must have the same nonzero sample count and nonempty feature/output axes"
)
comptime MLP_ADMIT_CLASSES_TEXT: StaticString = "ValueError: MLPClassifier needs at least two classes"


def mlp_admit_fit(x_rows: Int, x_cols: Int, y_rows: Int, y_cols: Int) raises:
    """The fit's shapes, in the door's words (`y_cols`: the regressor's outputs, the classifier's one code column)."""
    if x_rows == 0 or x_cols == 0 or y_cols == 0 or y_rows != x_rows:
        raise Error(MLP_ADMIT_SHAPE_TEXT)


def mlp_admit_classes(classes: Int) raises:
    """A classifier fit's class count, in the door's words."""
    if classes < 2:
        raise Error(MLP_ADMIT_CLASSES_TEXT)
