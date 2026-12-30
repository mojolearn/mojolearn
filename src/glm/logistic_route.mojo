# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device route of one LogisticRegression estimator, as native words.

The device words (`device=None | "gpu" | "cpu"`, their codes and refusals)
and the route value the estimator's owner holds are the shared ones
(core/device_route.mojo); this module adds only what the QN family resolves
and its typed view of the shared route (`logistic_route_pack` /
`logistic_route_view`: the QN entry in `entry`, two flag bits). A route holds the thin C entry of ONE column.

A route is resolved ONCE per estimator (glm/member_route_rows_fam2a.mojo
`logistic_route_row`; core/member_route_rule.mojo refuses a device or a mode
the library does not serve). Every later fit, decision_function, predict,
predict_proba, predict_log_proba and score calls through `route.driver`; none
of them tests the device, builds a mode word or reads a table.

RUN of this family is the two functions below: typed requests in, the
iteration count or nothing out.

Resolution is a metadata operation with no independent numerical work to
split; it runs at an estimator's first operation, never per row.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from glm.logistic_native_api import QN_NATIVE_COUNT
from glm.logistic_native_api import QnNativeDriver, QnFitRequest, QnQueryRequest


@fieldwise_init
struct LogisticRoute(Copyable, Movable):
    """Resolved entry of one estimator. `mode` is the word the compiled
    image itself reports (1 identical / 0 fast); `vendor` is 0 for the CPU
    image, else the process's device vendor word (1 Metal, 2 CUDA, 3 HIP)."""
    var device: Int
    var mode: Int
    var vendor: Int
    # The image has the row-argmax entry (QN_NATIVE_MULTICLASS); without it
    # predict of more than two classes takes the scores and the host argmax.
    var multiclass: Bool
    # False on every route: a fold's X is the fold slot's view (glm/logistic_member.mojo `_fold_op`).
    var fold: Bool
    var driver: QnNativeDriver


comptime _LOGISTIC_FLAG_MULTICLASS = 1
comptime _LOGISTIC_FLAG_FOLD = 2


def logistic_route_pack(route: LogisticRoute) -> DeviceRoute:
    """The shared route value the estimator's owner holds for `route`."""
    var packed = DeviceRoute(route.device)
    packed.mode = route.mode
    packed.vendor = route.vendor
    packed.entry = EntryRef(route.driver.entry, entry_ref_word(route.mode, route.vendor, QN_NATIVE_COUNT))
    packed.flags = ((_LOGISTIC_FLAG_MULTICLASS if route.multiclass else 0)
        | (_LOGISTIC_FLAG_FOLD if route.fold else 0))
    return packed


def logistic_route_view(packed: DeviceRoute) -> LogisticRoute:
    """One operation's typed view of the held route (six words, as the
    owner's copy was)."""
    return LogisticRoute(packed.device, packed.mode, packed.vendor,
        (packed.flags & _LOGISTIC_FLAG_MULTICLASS) != 0, (packed.flags & _LOGISTIC_FLAG_FOLD) != 0,
        QnNativeDriver(packed.entry.call))


def logistic_fit_run(route: LogisticRoute, request: QnFitRequest) raises -> Int:
    """RUN of fit: the solver of the route's image over the admitted words.
    Returns the iteration count; the coefficients, the two info words and the
    finite status are written through the request's addresses."""
    return route.driver.fit(request)


def logistic_query_run(route: LogisticRoute, operation: Int, request: QnQueryRequest) raises:
    """RUN of decision_function / predict / predict_proba / predict_log_proba:
    one entry of the route's image (QN_NATIVE_DECISION, _BINARY, _MULTICLASS
    or _PROBA) writing through the request's destination address."""
    route.driver.query(operation, request)
