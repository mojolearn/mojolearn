# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of every operation of the table "mojolearn.astro.v1" (lane nf-orbit, 2026-12-01): item i of
operation WHICH over the call's slot pointers p0..p8 (inputs, outputs, then the scratch slot; astro/plan.mojo), its
integer words `iw` and float words `fw`. The device kernel (astro/device.mojo `astro_kernel[WHICH]`, one thread per
item) and the host column (astro/host/host.mojo, one task per chunk of items) both call it, so the two columns
compute the same words by construction. WHICH is a compile-time word: each operation is its own kernel, with only
its own body's registers. The orbits' operations take p8, ASTRO_CONSTANTS_SLOT: the constants a call gives body by body.
No launch, no allocation, no Python."""
from astro.math import FPtr, IPtr
from astro.plan import (
    ASTRO_OP_QUAT_MULTIPLY, ASTRO_OP_QUAT_ROTATE, ASTRO_OP_QUAT_SLERP, ASTRO_OP_QUAT_TO_MATRIX,
    ASTRO_OP_MATRIX_TO_QUAT, ASTRO_OP_QUAT_TO_EULER, ASTRO_OP_EULER_TO_QUAT, ASTRO_OP_GEODETIC_TO_ECEF,
    ASTRO_OP_ECEF_TO_GEODETIC, ASTRO_OP_TO_LOCAL, ASTRO_OP_FROM_LOCAL, ASTRO_OP_ECI_ROTATE, ASTRO_OP_EARTH_ROTATION,
    ASTRO_OP_HAVERSINE, ASTRO_OP_VINCENTY_INVERSE, ASTRO_OP_VINCENTY_DIRECT, ASTRO_OP_KEPLER_TO_STATE,
    ASTRO_OP_STATE_TO_KEPLER, ASTRO_OP_KEPLER_PROPAGATE, ASTRO_OP_PROPAGATE_RK4, ASTRO_OP_PROPAGATE_RK45,
    ASTRO_OP_PROPAGATE_LEAPFROG, ASTRO_OP_PROPAGATE_RK23, ASTRO_OP_GEODETIC_TO_ECEF_GIVEN, ASTRO_OP_ECEF_TO_GEODETIC_GIVEN,
    ASTRO_OP_TO_LOCAL_GIVEN, ASTRO_OP_FROM_LOCAL_GIVEN,
)
from astro.attitude import (
    quat_multiply_item, quat_rotate_item, quat_slerp_item, quat_to_matrix_item, matrix_to_quat_item,
    quat_to_euler_item, euler_to_quat_item,
)
from astro.geodesy import (
    geodetic_to_ecef_item, ecef_to_geodetic_item, to_local_item, from_local_item, eci_rotate_item,
    earth_rotation_item, haversine_item, vincenty_inverse_item, vincenty_direct_item,
)
from astro.orbit import kepler_to_state_item, state_to_kepler_item, kepler_propagate_item, propagate_item
from astro.orbit_ivs import propagate_ivs_item


@always_inline
def astro_item[WHICH: Int](p0: FPtr, p1: FPtr, p2: FPtr, p3: FPtr, p4: FPtr, p5: FPtr, p6: FPtr, p7: FPtr, p8: FPtr,
                           iw: IPtr, fw: FPtr, i: Int):
    comptime if WHICH == ASTRO_OP_QUAT_MULTIPLY:
        quat_multiply_item(p0, p1, p2, iw, i)
    elif WHICH == ASTRO_OP_QUAT_ROTATE:
        quat_rotate_item(p0, p1, p2, iw, i)
    elif WHICH == ASTRO_OP_QUAT_SLERP:
        quat_slerp_item(p0, p1, p2, p3, iw, i)
    elif WHICH == ASTRO_OP_QUAT_TO_MATRIX:
        quat_to_matrix_item(p0, p1, iw, i)
    elif WHICH == ASTRO_OP_MATRIX_TO_QUAT:
        matrix_to_quat_item(p0, p1, iw, i)
    elif WHICH == ASTRO_OP_QUAT_TO_EULER:
        quat_to_euler_item(p0, p1, iw, i)
    elif WHICH == ASTRO_OP_EULER_TO_QUAT:
        euler_to_quat_item(p0, p1, iw, i)
    elif WHICH == ASTRO_OP_GEODETIC_TO_ECEF or WHICH == ASTRO_OP_GEODETIC_TO_ECEF_GIVEN:
        geodetic_to_ecef_item[WHICH == ASTRO_OP_GEODETIC_TO_ECEF_GIVEN](p0, p1, p2, p3, p4, p5, iw, fw, i)
    elif WHICH == ASTRO_OP_ECEF_TO_GEODETIC or WHICH == ASTRO_OP_ECEF_TO_GEODETIC_GIVEN:
        ecef_to_geodetic_item[WHICH == ASTRO_OP_ECEF_TO_GEODETIC_GIVEN](p0, p1, p2, p3, p4, p5, iw, fw, i)
    elif WHICH == ASTRO_OP_TO_LOCAL or WHICH == ASTRO_OP_TO_LOCAL_GIVEN:
        to_local_item[WHICH == ASTRO_OP_TO_LOCAL_GIVEN](p0, p1, p2, p3, p4, p5, p6, p7, p8, iw, fw, i)
    elif WHICH == ASTRO_OP_FROM_LOCAL or WHICH == ASTRO_OP_FROM_LOCAL_GIVEN:
        from_local_item[WHICH == ASTRO_OP_FROM_LOCAL_GIVEN](p0, p1, p2, p3, p4, p5, p6, p7, p8, iw, fw, i)
    elif WHICH == ASTRO_OP_ECI_ROTATE:
        eci_rotate_item(p0, p1, p2, p3, p4, p5, p6, iw, i)
    elif WHICH == ASTRO_OP_EARTH_ROTATION:
        earth_rotation_item(p0, p1, p2, iw, i)
    elif WHICH == ASTRO_OP_HAVERSINE:
        haversine_item(p0, p1, p2, p3, p4, iw, fw, i)
    elif WHICH == ASTRO_OP_VINCENTY_INVERSE:
        vincenty_inverse_item(p0, p1, p2, p3, p4, p5, p6, iw, fw, i)
    elif WHICH == ASTRO_OP_VINCENTY_DIRECT:
        vincenty_direct_item(p0, p1, p2, p3, p4, p5, p6, iw, fw, i)
    elif WHICH == ASTRO_OP_KEPLER_TO_STATE:
        kepler_to_state_item(p0, p1, p2, p3, p4, p5, p6, p7, p8, iw, fw, i)
    elif WHICH == ASTRO_OP_STATE_TO_KEPLER:
        state_to_kepler_item(p0, p1, p2, p3, p4, p5, p6, p7, p8, iw, fw, i)
    elif WHICH == ASTRO_OP_KEPLER_PROPAGATE:
        kepler_propagate_item(p0, p1, p2, p3, p4, p8, iw, fw, i)
    elif WHICH >= ASTRO_OP_PROPAGATE_RK23:  # 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA', then each with its bodies' constants
        propagate_ivs_item[WHICH](p0, p1, p2, p3, p4, p5, p8, iw, fw, i)
    else:
        # the four propagators: METHOD 0 RK4, 1 RK45, 2 leapfrog, 3 Yoshida 4; slot 5 is the scratch slot
        propagate_item[WHICH - ASTRO_OP_PROPAGATE_RK4](p0, p1, p2, p3, p4, p5, p8, iw, fw, i)
