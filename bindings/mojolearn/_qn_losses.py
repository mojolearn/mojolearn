# SPDX-License-Identifier: Apache-2.0
"""The quasi-Newton solver's loss ids, in a module no family owns (lane
host-glue-finish-1, 2026-11-28).

`linear_model` (LogisticRegression, QNRegressor) and `svm` (LinearSVC,
LinearSVR) pass these to the same compiled solver. They were defined in
`linear_model`, so `svm` imported the linear family's public module for four
integers. Both import them from here; `linear_model._QN_LOSS_*` keep
resolving. Constants only: no import, no connection.
"""

#: `glm/impl/linear_model/qn.mojo`'s ids, the 14th `qn_fit` field.
_QN_LOSS_LOGISTIC = 0
_QN_LOSS_SQUARED = 1
_QN_LOSS_SOFTMAX = 2
_QN_LOSS_SVC_L1 = 3
_QN_LOSS_SVC_L2 = 4
_QN_LOSS_SVR_L1 = 5
_QN_LOSS_SVR_L2 = 6
_QN_LOSS_ABS = 7
