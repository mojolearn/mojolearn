# SPDX-License-Identifier: Apache-2.0
# The `family_pk_*` operation names of the classical owner's code table (lane pk-ode-1, 2026-11-29): the public
# functions of python/mojolearn/pkpd.py. bindings/native_operation_codes.mojo reads this file once per process, at
# table fill, AFTER every other family owner's file, so no existing name's lookup, route or leaf changes. A leaf: no
# Python, no imports of an owner. Owner FR_PKPD (served by the linalg door, bindings/classical_linalg_door.mojo, tested
# after the three linalg owners). A constant is `PKPD_OPN_<operation name, upper case>`.

comptime PKPD_OPN_FAMILY_PK_EXPM = 0
comptime PKPD_OPN_FAMILY_PK_EXPM_MULTIPLY = 1
comptime PKPD_OPN_FAMILY_PK_SIMULATE = 2


def operation_names_pkpd(mut names: List[String], mut leaves: List[Int]):
    """Straight-line appends, once per process."""
    names.append("family_pk_expm")
    leaves.append(PKPD_OPN_FAMILY_PK_EXPM)
    names.append("family_pk_expm_multiply")
    leaves.append(PKPD_OPN_FAMILY_PK_EXPM_MULTIPLY)
    names.append("family_pk_simulate")
    leaves.append(PKPD_OPN_FAMILY_PK_SIMULATE)
