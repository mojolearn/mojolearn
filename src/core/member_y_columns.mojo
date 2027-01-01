# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH FAMILIES' FITS READ SEVERAL COLUMNS OF y IN A HAND-OFF SLOT (lanes w1090c, w1090i; a leaf of its own since lane
w1177): a search asks it of its candidates, which have no record; a fit's own y goes by the words its family says,
MEMBER_READS_Y_COLUMNS and MEMBER_READS_LABEL_COLUMNS (core/abi/abi_reads.mojo), and
tools/tests/test_abi_split_apply.py holds these lists and those words equal. The capability bit MEMBER_DEVICE_Y_FIT
says only that a fit reads one column there. No import but the families' numbers; no state."""
from core.member_families import (
    MEMBER_FAMILY_EXTRA_TREES, MEMBER_FAMILY_FORECAST, MEMBER_FAMILY_FORECAST_SEQ, MEMBER_FAMILY_FORECAST_X, MEMBER_FAMILY_FOREST,
    MEMBER_FAMILY_GBDT, MEMBER_FAMILY_GP, MEMBER_FAMILY_KERNEL_RIDGE, MEMBER_FAMILY_LINEAR, MEMBER_FAMILY_LINEAR_EXT,
    MEMBER_FAMILY_MLP, MEMBER_FAMILY_NN_SEQUENTIAL, MEMBER_FAMILY_PLS, MEMBER_FAMILY_PREP, MEMBER_FAMILY_SURVX, MEMBER_FAMILY_TREE,
    MEMBER_FAMILY_XLINEAR,
)
from core.member_family_dummy import MEMBER_FAMILY_DUMMY


@always_inline
def member_targets_wide(family: Int) -> Bool:
    """The families whose fit reads several columns of TARGETS in a slot, rows x targets words row by row: LinearRegression
    and Ridge (glm/linear_member.mojo `_fit_whole`), the LinearExt kinds, PLS, the boosting family (MultiRMSE), the forests,
    extra-trees and single trees (ensemble/mojolearn_rf_multi_run.mojo), RidgeCV (x_linear/xlinear_member.mojo `_targets`),
    KernelRidge, the forecasters (a series a column; Croston's, GARCH's and Prophet's too), MLPRegressor,
    GaussianProcessRegressor, Sequential, DummyRegressor, RandomSurvivalForest ((event, time) rows; the others of its family
    refuse them) and RegressOut (its covariates; TargetEncoder, of the same family, refuses a second column).
    A k-NN or radius estimator and the SGD-like entries read one column there. A few compares, once a fit."""
    return (family == MEMBER_FAMILY_LINEAR or family == MEMBER_FAMILY_LINEAR_EXT or family == MEMBER_FAMILY_PLS
            or family == MEMBER_FAMILY_GBDT or family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_EXTRA_TREES
            or family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_XLINEAR or family == MEMBER_FAMILY_KERNEL_RIDGE
            or family == MEMBER_FAMILY_FORECAST or family == MEMBER_FAMILY_FORECAST_SEQ or family == MEMBER_FAMILY_MLP
            or family == MEMBER_FAMILY_FORECAST_X or family == MEMBER_FAMILY_SURVX or family == MEMBER_FAMILY_PREP
            or family == MEMBER_FAMILY_GP or family == MEMBER_FAMILY_NN_SEQUENTIAL or family == MEMBER_FAMILY_DUMMY)


@always_inline
def member_codes_wide(family: Int) -> Bool:
    """The families whose fit reads several columns of CLASS CODES in a slot, rows x outputs int32 words, each output's own:
    the forests, the extra-trees and the single trees (ensemble/forest_member_run.mojo `_fit_handed`), and
    DummyClassifier. A few compares, once a fit."""
    return (family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_EXTRA_TREES or family == MEMBER_FAMILY_TREE
            or family == MEMBER_FAMILY_DUMMY)
