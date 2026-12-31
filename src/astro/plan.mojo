# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The astro family's table "mojolearn.astro.v1" (lane nf-orbit, 2026-12-01): its operations, the integer and float
words one call carries, and the count checks both tables (astro/native.mojo, astro/host/native.mojo) run before any
work. No GPU import, no Python.

EVERY OPERATION IS A MAP OVER ITEMS. An item is one rotation, one point, one pair of points, one orbit or one body of
an ensemble; item i reads its inputs and writes its outputs and nothing else, so the device runs one thread per item
and the host one contiguous chunk of items per task, both through the same body (astro/items.mojo `astro_item`).

SLOTS. A call has at most 9 buffer slots, inputs first, then outputs, then (propagation only) one scratch slot that
is not an address of the call: the device allocates it, the host allocates it. Slot s holds `W_CNT + s` float32
words and item i reads it from element `i * W_STR[s]`: the stride is the item's width, or 0 for an input given once
for every item (a broadcast: one quaternion applied to many vectors, one origin for many points, the output times
shared by every body).

    op  operation            inputs (width)                         outputs (width)             words      floats
    1   quaternion_multiply  p (4), q (4)                           r (4)                        SF         -
    2   quaternion_rotate    q (4), v (3)                           r (3)                        SF INV     -
    3   quaternion_slerp     q0 (4), q1 (4), t (1)                  r (4)                        SF         -
    4   quaternion_to_matrix q (4)                                  m (9, row-major)             SF         -
    5   matrix_to_quaternion m (9)                                  q (4)                        SF         -
    6   quaternion_to_euler  q (4)                                  angles (3)                   SF AX EXT DEG
    7   euler_to_quaternion  angles (NAX)                           q (4)                        SF AX EXT DEG NAX
    8   geodetic2ecef        lat, lon, alt                          x, y, z                      DEG
    9   ecef2geodetic        x, y, z                                lat, lon, alt                DEG
    10  to local             a, b, c, lat0, lon0, h0                e, n, u (or n, e, d)         DEG IN OUT
    11  from local           e, n, u (or n, e, d), lat0, lon0, h0   x, y, z (or lat, lon, h)     DEG IN OUT
    12  eci rotation         x, y, z, era                           x, y, z                      OUT        -
    13  earth_rotation_angle jd_day, jd_fraction                    era                          -          -
    14  haversine_distance   lat1, lon1, lat2, lon2                 d                            DEG        radius
    15  vincenty_inverse     lat1, lon1, lat2, lon2                 s, az1, az2                  DEG IT     tol
    16  vincenty_direct      lat1, lon1, az1, s                     lat2, lon2, az2              DEG IT     tol
    17  kepler_to_state      a, ecc, inc, raan, argp, nu            r (3), v (3)                 DEG        mu
    18  state_to_kepler      r (3), v (3)                           a, ecc, inc, raan, argp, nu  DEG        mu
    19  kepler_propagate     r0 (3), v0 (3), t (T, shared)          r (T x 3), v (T x 3)         T IT       mu
    20  propagate, RK4       r0 (3), v0 (3), t (T, shared)          r (T x 3), v (T x 3)         T FORCE IT the force
    21  propagate, RK45      (the same, scratch ASTRO_WS words per body)                                     model and
    22  propagate, leapfrog                                                                                  step words
    23  propagate, Yoshida 4                                                                                 (F_*)
    24 .. 27  8 .. 11 on a given ellipsoid (the same slots and words)                                        F_ELL's six
    28 .. 32  propagate, RK23, DOP853, Radau, BDF, LSODA (21's slots and words, more scratch; more float words behind
              F_LEN and more ints behind W_LEN: astro/orbit_ivs.mojo)
    33 .. 37  28 .. 32 with constants given body by body (lane w1227, below)

A FORCE'S CONSTANTS BODY BY BODY (lane w1227, 2026-12-31): mu, J2, r_eq, the drag's numbers and g (F_MU .. F_G) are one
float word each of a call that gives each as one number of the host. One given otherwise (one value a body, or a number
that lies on the device) is an array of the call: bit k of OW_GIVEN for constant F_ word k, bit k of OW_EACH where it has a
value for each body. Their addresses follow the outputs', in the order of k, and their words stand one array after another
in slot ASTRO_CONSTANTS_SLOT, which no operation that takes one uses otherwise. 17 .. 23 read them once a body
(astro/orbit.mojo `forces_of_body`); the steps of 28 .. 32 read the float words at every evaluation, so with such
constants they are operations of their own, whose bodies keep theirs in their scratch, and 28 .. 32 test nothing.
"""

comptime ASTRO_OP_NUMERIC_MODE = 0
comptime ASTRO_OP_QUAT_MULTIPLY = 1
comptime ASTRO_OP_QUAT_ROTATE = 2
comptime ASTRO_OP_QUAT_SLERP = 3
comptime ASTRO_OP_QUAT_TO_MATRIX = 4
comptime ASTRO_OP_MATRIX_TO_QUAT = 5
comptime ASTRO_OP_QUAT_TO_EULER = 6
comptime ASTRO_OP_EULER_TO_QUAT = 7
comptime ASTRO_OP_GEODETIC_TO_ECEF = 8
comptime ASTRO_OP_ECEF_TO_GEODETIC = 9
comptime ASTRO_OP_TO_LOCAL = 10
comptime ASTRO_OP_FROM_LOCAL = 11
comptime ASTRO_OP_ECI_ROTATE = 12
comptime ASTRO_OP_EARTH_ROTATION = 13
comptime ASTRO_OP_HAVERSINE = 14
comptime ASTRO_OP_VINCENTY_INVERSE = 15
comptime ASTRO_OP_VINCENTY_DIRECT = 16
comptime ASTRO_OP_KEPLER_TO_STATE = 17
comptime ASTRO_OP_STATE_TO_KEPLER = 18
comptime ASTRO_OP_KEPLER_PROPAGATE = 19
comptime ASTRO_OP_PROPAGATE_RK4 = 20
comptime ASTRO_OP_PROPAGATE_RK45 = 21
comptime ASTRO_OP_PROPAGATE_LEAPFROG = 22
comptime ASTRO_OP_PROPAGATE_YOSHIDA4 = 23
#: the frames (8 .. 11, in their order) on an ellipsoid the call gives, F_ELL's words: operations of their own, for a WGS-84
#: frame's words are constants of its code
comptime ASTRO_OP_GEODETIC_TO_ECEF_GIVEN = 24
comptime ASTRO_OP_ECEF_TO_GEODETIC_GIVEN = 25
comptime ASTRO_OP_TO_LOCAL_GIVEN = 26
comptime ASTRO_OP_FROM_LOCAL_GIVEN = 27
comptime ASTRO_OP_PROPAGATE_RK23 = 28
comptime ASTRO_OP_PROPAGATE_DOP853 = 29
comptime ASTRO_OP_PROPAGATE_RADAU = 30
comptime ASTRO_OP_PROPAGATE_BDF = 31
comptime ASTRO_OP_PROPAGATE_LSODA = 32
#: 28 .. 32, in their order, with a force's constants given body by body (module note)
comptime ASTRO_OP_PROPAGATE_RK23_BODIES = 33
comptime ASTRO_OP_PROPAGATE_LSODA_BODIES = 37
comptime ASTRO_OPERATIONS = 38
#: how far such an operation is past its own
comptime ASTRO_BODIES_SHIFT = ASTRO_OP_PROPAGATE_RK23_BODIES - ASTRO_OP_PROPAGATE_RK23
#: The most float words of a call: F_LEN, or with the coefficients of 28 .. 32 behind them (LSODA's 322, DOP853's fewer)
comptime ASTRO_MOST_FLOATS = 1024
#: how far a frame's operation on a given ellipsoid is past its WGS-84 one (no code of the table)
comptime ASTRO_GIVEN_SHIFT = ASTRO_OP_GEODETIC_TO_ECEF_GIVEN - ASTRO_OP_GEODETIC_TO_ECEF

#: The most buffer slots of one call (inputs, outputs and the scratch slot together).
comptime ASTRO_SLOTS = 9
#: The slot of the constants given body by body, and how many constants there are (F_MU .. F_G; module note)
comptime ASTRO_CONSTANTS_SLOT = 8
comptime ASTRO_CONSTANTS = 9

# ---------------------------------------------------------------- integer words (the table's List[Int])
comptime W_N = 0  # items
comptime W_NIN = 1  # input slots
comptime W_NOUT = 2  # output slots
comptime W_NSCR = 3  # scratch words per item (0: no scratch slot)
comptime W_CNT = 4  # ASTRO_SLOTS words: float32 words of each slot
comptime W_STR = W_CNT + ASTRO_SLOTS  # ASTRO_SLOTS words: each slot's per-item element stride (0: broadcast)
comptime W_OP = W_STR + ASTRO_SLOTS  # the operation's own words
comptime OW_SF = W_OP + 0  # 1: quaternions are (w, x, y, z); 0: (x, y, z, w), SciPy's default
comptime OW_INVERSE = W_OP + 1  # 1: rotate by the inverse
comptime OW_AXI = W_OP + 2  # Euler axis indices 0..2 of the sequence, in its written order
comptime OW_AXJ = W_OP + 3
comptime OW_AXK = W_OP + 4
comptime OW_EXTRINSIC = W_OP + 5  # 1: lower-case (extrinsic) sequence
comptime OW_DEG = W_OP + 6  # 1: angles in and out are degrees
comptime OW_NAXES = W_OP + 7  # Euler angles given per item (1..3)
comptime OW_IN_KIND = W_OP + 8  # to local: 1 the input is geodetic; from local: 1 the input is NED
comptime OW_OUT_KIND = W_OP + 9  # to local: 1 NED out; from local: 1 geodetic out; eci: 1 ECI -> ECEF
comptime OW_MAXIT = W_OP + 10  # Vincenty's iteration cap, Kepler's Newton count, the propagators' step cap
comptime OW_T = W_OP + 11  # output times T (19..23)
comptime OW_FORCE = W_OP + 12  # the force model (ASTRO_FORCE_*)
#: lane w891: which slots are device memory, bit s for slot s (an array lent there, core/device_lent.mojo, and the outputs of
#: such a call); bit ASTRO_SLOTS + k for constant k of OW_GIVEN; 0 on the CPU column
comptime W_LENT = W_OP + 13
comptime OW_GIVEN = W_OP + 14  # bit k: constant k (F_MU + k) stands in ASTRO_CONSTANTS_SLOT, not in the float words
comptime OW_EACH = W_OP + 15  # bit k: with one value a body
comptime W_LEN = W_OP + 16

# ---------------------------------------------------------------- float words (the table's List[Float64])
comptime F_PARAM = 0  # 14: radius; 15, 16: tol; 17..19: mu (F_MU)
comptime F_ELL = 0  # 24 .. 27: a, b, e^2, e'^2, 1 - e^2, 1 - f (astro/geodesy.mojo `Ellipse`)
comptime F_MU = 0
comptime F_J2 = 1
comptime F_REQ = 2  # equatorial radius (m)
comptime F_BC = 3  # ballistic coefficient Cd * A / m (m^2 / kg)
comptime F_RHO0 = 4  # density at the reference height (kg / m^3)
comptime F_H0 = 5  # reference height (m)
comptime F_HSCALE = 6  # scale height (m)
comptime F_OMEGA = 7  # the atmosphere's rotation rate (rad / s)
comptime F_G = 8  # the ballistic model's uniform gravity (m / s^2)
comptime F_DT = 9  # the fixed-step methods' largest step (s)
comptime F_RTOL = 10
comptime F_ATOL = 11
comptime F_MAXSTEP = 12
comptime F_FIRST = 13  # RK45 first step; 0: SciPy's select_initial_step
comptime F_T0 = 14  # the start time of r0, v0
comptime F_LEN = 16

# ---------------------------------------------------------------- force models (OW_FORCE)
comptime ASTRO_FORCE_TWO_BODY = 0
comptime ASTRO_FORCE_J2 = 1
comptime ASTRO_FORCE_DRAG = 2  # two-body + drag
comptime ASTRO_FORCE_J2_DRAG = 3
comptime ASTRO_FORCE_BALLISTIC = 4  # flat Earth: uniform gravity -z, drag in an exponential atmosphere of z

#: Scratch words of one propagated body: RK45's y, f, K (7 x 6), y_new, y_old and two scratch states (78), rounded up.
comptime ASTRO_WS = 80

#: The largest scratch slot one call may ask for (words), and the largest slot any call may name.
comptime ASTRO_MAX_WORDS = 2147483647


def astro_slots_of_frame(op: Int) -> Tuple[Int, Int]:
    """`astro_slots` of 8 .. 11: three words of a point, and of a local frame its origin's three."""
    return (6, 3) if op >= ASTRO_OP_TO_LOCAL else (3, 3)


def astro_slots(op: Int) -> Tuple[Int, Int]:
    """(input slots, output slots) of `op`; (-1, -1) for an unknown operation."""
    if op == ASTRO_OP_QUAT_MULTIPLY:
        return (2, 1)
    if op == ASTRO_OP_QUAT_ROTATE:
        return (2, 1)
    if op == ASTRO_OP_QUAT_SLERP:
        return (3, 1)
    if op == ASTRO_OP_QUAT_TO_MATRIX or op == ASTRO_OP_MATRIX_TO_QUAT:
        return (1, 1)
    if op == ASTRO_OP_QUAT_TO_EULER or op == ASTRO_OP_EULER_TO_QUAT:
        return (1, 1)
    if astro_is_ivs(op):
        return (3, 2)
    if op >= ASTRO_OP_GEODETIC_TO_ECEF_GIVEN and op <= ASTRO_OP_FROM_LOCAL_GIVEN:
        return astro_slots_of_frame(op - ASTRO_GIVEN_SHIFT)
    if op >= ASTRO_OP_GEODETIC_TO_ECEF and op <= ASTRO_OP_FROM_LOCAL:
        return astro_slots_of_frame(op)
    if op == ASTRO_OP_ECI_ROTATE:
        return (4, 3)
    if op == ASTRO_OP_EARTH_ROTATION:
        return (2, 1)
    if op == ASTRO_OP_HAVERSINE:
        return (4, 1)
    if op == ASTRO_OP_VINCENTY_INVERSE or op == ASTRO_OP_VINCENTY_DIRECT:
        return (4, 3)
    if op == ASTRO_OP_KEPLER_TO_STATE:
        return (6, 2)
    if op == ASTRO_OP_STATE_TO_KEPLER:
        return (2, 6)
    if op >= ASTRO_OP_KEPLER_PROPAGATE and op <= ASTRO_OP_PROPAGATE_YOSHIDA4:
        return (3, 2)
    return (-1, -1)


def astro_is_propagate(op: Int) -> Bool:
    return (op >= ASTRO_OP_PROPAGATE_RK4 and op <= ASTRO_OP_PROPAGATE_YOSHIDA4) or astro_is_ivs(op)


def astro_is_ivs(op: Int) -> Bool:
    """The propagators of astro/orbit_ivs.mojo."""
    return op >= ASTRO_OP_PROPAGATE_RK23 and op <= ASTRO_OP_PROPAGATE_LSODA_BODIES


def astro_takes_constants(op: Int) -> Bool:
    """Whether a constant of `op` may be given body by body: the Kepler operations and the propagators, but for those whose
    form with such constants is an operation of its own."""
    return (op >= ASTRO_OP_KEPLER_TO_STATE and op <= ASTRO_OP_PROPAGATE_YOSHIDA4) or op >= ASTRO_OP_PROPAGATE_RK23_BODIES


def astro_constant_count(p: List[Int], k: Int) -> Int:
    """The values of constant `k` in ASTRO_CONSTANTS_SLOT: 0 where it is a float word, else one, or one a body."""
    if (p[OW_GIVEN] >> k) & 1 == 0:
        return 0
    return p[W_N] if (p[OW_EACH] >> k) & 1 != 0 else 1


def astro_native_words(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Every operation's address, word and float counts, its slot counts and strides, and no null address. The
    door forms these words; this is the table's own refusal of a malformed call (a caller other than the door)."""
    var slots = astro_slots(op)
    var nin = slots[0]
    var nout = slots[1]
    if nin < 0:
        raise Error("astro native ABI: unknown operation " + String(op))
    var ivs = astro_is_ivs(op)
    if len(p) != W_LEN or (len(f) != F_LEN and not (ivs and len(f) > F_LEN)):
        raise Error("astro native ABI: operation " + String(op) + " takes " + String(W_LEN) + " ints and "
                    + String(F_LEN) + " floats, got " + String(len(p)) + " and " + String(len(f)))
    if p[W_NIN] != nin or p[W_NOUT] != nout:
        raise Error("astro native ABI: operation " + String(op) + " has " + String(nin) + " inputs and "
                    + String(nout) + " outputs")
    var n = p[W_N]
    if n < 1 or n > ASTRO_MAX_WORDS:
        raise Error("astro native ABI: item count " + String(n))
    var arrays = 0  # the constants given body by body
    if p[OW_GIVEN] != 0 or op >= ASTRO_OP_PROPAGATE_RK23_BODIES:
        var words = 0
        for k in range(ASTRO_CONSTANTS):  # small-loop(the constants)
            var count = astro_constant_count(p, k)
            words += count
            arrays += 1 if count > 0 else 0
        if (not astro_takes_constants(op) or arrays == 0 or p[OW_GIVEN] >> ASTRO_CONSTANTS != 0
                or words != p[W_CNT + ASTRO_CONSTANTS_SLOT]):
            raise Error("astro native ABI: operation " + String(op) + " with constants " + String(p[OW_GIVEN])
                        + " given body by body in " + String(p[W_CNT + ASTRO_CONSTANTS_SLOT]) + " words")
    if len(a) != nin + nout + arrays:
        raise Error("astro native ABI: operation " + String(op) + " takes " + String(nin + nout + arrays)
                    + " addresses, got " + String(len(a)))
    for i in range(len(a)):  # small-loop(the slots' and the constants' addresses)
        if a[i] == 0:
            raise Error("astro native ABI: null address " + String(i))
    var scr = p[W_NSCR]
    if astro_is_propagate(op):
        if (scr != ASTRO_WS if not ivs else scr < 1) or nin + nout + 1 > ASTRO_SLOTS:
            raise Error("astro native ABI: a propagation takes one scratch slot of " + String(ASTRO_WS) + " words")
    elif scr != 0:
        raise Error("astro native ABI: operation " + String(op) + " takes no scratch slot")
    for s in range(nin + nout):  # small-loop(at most ASTRO_SLOTS slots)
        var cnt = p[W_CNT + s]
        var st = p[W_STR + s]
        if cnt < 1 or cnt > ASTRO_MAX_WORDS or st < 0:
            raise Error("astro native ABI: slot " + String(s) + " counts " + String(cnt) + " words, stride "
                        + String(st))
        if st > 0 and (n - 1) * st >= cnt:
            raise Error("astro native ABI: slot " + String(s) + " is shorter than its items")
    if scr > 0:
        var s = nin + nout
        if p[W_CNT + s] != n * scr or p[W_STR + s] != scr:
            raise Error("astro native ABI: the scratch slot must hold " + String(scr) + " words per item")
