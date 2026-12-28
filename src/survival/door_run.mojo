# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The survival door's decisions on typed words (lane typed-core-L7, 2026-12-04; docs/plans/TYPED_CORE.md section 1):
what bindings/survival_native_door.mojo made inline between UNPACK and the request, made once here. Python-free.

    surv_km_at_kind(kind)                 a Kaplan-Meier read other than the four refused
    surv_km_at_width(kind)                one value per input, three for the at-risk counts
    surv_check_probabilities(p, n)        every percentile probability in [0, 1]
    surv_check_groups(na, nb)             logrank_test's two groups each non-empty
    surv_join(a, b, na, nb)               the two groups' words end to end (0 address: ones)
    surv_group_codes(na, nb)              the group codes: A 0, B 1
    surv_check_label_count(labels, n)     multivariate_logrank_test's one label per duration
    surv_check_group_count(k)             and at least two groups

Every moved decision, old site -> new site (the door's expressions and words, so no value changes):

    unknown read refusal       survival_km_at inline                         surv_km_at_kind
    output width               `3 if kind == KM_AT_RISK_COUNTS else 1`       surv_km_at_width
    p range (a value loop)     survival_km_at inline loop                    surv_check_probabilities
    empty group refusal        survival_logrank_two inline                   surv_check_groups
    joined durations/events/   door `_join`                                  surv_join
    weights
    group codes (label coding) survival_logrank_two inline fill + zeroing    surv_group_codes
    label count, k < 2         survival_logrank inline                       surv_check_label_count,
                                                                                 surv_check_group_count
"""
from std.memory import unsafe_memcpy, unsafe_memset_zero
from survival.common import F64P
from survival.km_words import KM_AT_SURVIVAL, KM_AT_RISK_COUNTS


@always_inline
def surv_km_at_kind(kind: Int) raises:
    if kind < KM_AT_SURVIVAL or kind > KM_AT_RISK_COUNTS:
        raise Error("RuntimeError: unknown Kaplan-Meier read " + String(kind))


@always_inline
def surv_km_at_width(kind: Int) -> Int:
    return 3 if kind == KM_AT_RISK_COUNTS else 1


def surv_check_probabilities(p: F64P, n: Int) raises:
    """A percentile read's probabilities, each in [0, 1] (NaN refused)."""
    for j in range(n):  # small-loop(the caller's probabilities: an admission check)
        if not (p[unsafe_offset=j] >= 0.0 and p[unsafe_offset=j] <= 1.0):
            raise Error("ValueError: KaplanMeierFitter: p must be in [0, 1]")


@always_inline
def surv_check_groups(na: Int, nb: Int) raises:
    if na < 1 or nb < 1:
        raise Error("ValueError: logrank_test: each group needs at least one subject")


def surv_join(a: Int, b: Int, na: Int, nb: Int) -> List[Float64]:
    """The two groups' words end to end; a group whose address is 0 (no input) is ones."""
    var joined = List[Float64](length=na + nb, fill=1.0)
    if a != 0:
        unsafe_memcpy(dest=joined.unsafe_ptr(), src=F64P(unsafe_from_address=a), count=na)
    if b != 0:
        unsafe_memcpy(dest=joined.unsafe_ptr().unsafe_offset(na), src=F64P(unsafe_from_address=b), count=nb)
    return joined^


def surv_group_codes(na: Int, nb: Int) -> List[Int32]:
    """logrank_test's group codes: A is 0, B is 1 (a fill and one zeroing of A's words)."""
    var codes = List[Int32](length=na + nb, fill=Int32(1))
    unsafe_memset_zero(codes.unsafe_ptr(), na)
    return codes^


@always_inline
def surv_check_label_count(labels: Int, n: Int) raises:
    if labels != n:
        raise Error("ValueError: multivariate_logrank_test: groups has " + String(labels) + " labels for "
                    + String(n) + " durations")


@always_inline
def surv_check_group_count(k: Int) raises:
    if k < 2:
        raise Error("ValueError: multivariate_logrank_test: groups must hold at least two different labels")
