# SPDX-License-Identifier: Apache-2.0
# The operation words of the pkpd family's entry `x_pkpd_call(model, op, args, context)` (bindings/pkpd_family_door.mojo,
# registered by `_mojolearn_pkpd_host`): the public functions of python/mojolearn/_pmx_numerics.py, which spells the
# same numbers. Lane pk-ode-1 (2026-11-29) made them the `family_pk_*` names of the shared operation table, served by
# the linalg door; lane audit-build (2026-11-29) took them out of that table (bindings/native_operation_codes.mojo
# no longer imports this file), so no binding outside the pkpd family compiles it. A leaf: no Python, no imports.
# A constant is `PKPD_OPN_<function, upper case>`.

comptime PKPD_OPN_FAMILY_PK_EXPM = 0
comptime PKPD_OPN_FAMILY_PK_EXPM_MULTIPLY = 1
comptime PKPD_OPN_FAMILY_PK_SIMULATE = 2
