# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of `mojolearn.astro` (lane typed-core-L3, 2026-12-04; docs/plans/TYPED_CORE.md): every decision of the
family's door as typed Mojo. Imports no Python.

The door (bindings/astro_door.mojo) is UNPACK (each Python argument admitted: an array as C-order float32 words, a
number, a flag or a string, refused by type), the RUN functions here (the item plan and broadcast strides, the output
and trajectory shapes and their size refusal, the header words, the Euler sequence, method and force codes, every
range refusal, the fixed-step span check), the GIL-released table call, then PACK (wrap the outputs). Each function is
the door's old expression moved unchanged (the old -> new table is in the lane's RESULT). The oracle check
(checks/native_tests/oracle_astro.mojo) writes its header words through the same `astro_header_*` functions.
"""
from astro.plan import (
    ASTRO_OP_PROPAGATE_RK4, ASTRO_OP_PROPAGATE_RK45, ASTRO_OP_PROPAGATE_LEAPFROG, ASTRO_OP_PROPAGATE_YOSHIDA4,
    W_N, W_NIN, W_NOUT, W_NSCR, W_CNT, W_STR, W_LEN, OW_AXI, OW_AXJ, OW_AXK, OW_EXTRINSIC, OW_NAXES, OW_T, F_LEN,
    ASTRO_WS, ASTRO_FORCE_TWO_BODY, ASTRO_FORCE_J2, ASTRO_FORCE_DRAG, ASTRO_FORCE_J2_DRAG, ASTRO_OP_KEPLER_PROPAGATE,
    ASTRO_OP_PROPAGATE_BDF, ASTRO_OP_PROPAGATE_DOP853, ASTRO_OP_PROPAGATE_LSODA, ASTRO_OP_PROPAGATE_RADAU,
    ASTRO_OP_PROPAGATE_RK23, ASTRO_CONSTANTS_SLOT, ASTRO_SLOTS, OW_EACH, OW_GIVEN, W_LENT, astro_is_ivs,
)
from astro.orbit_ivs import orbit_ivs_scratch

#: Every input and output holds at most this many float32 words (Int32 offsets in the kernels).
comptime ASTRO_MAX_ELEMENTS = 2147483647


def astro_where(name: String) -> String:
    return "mojolearn.astro." + name


def astro_positive[T: DType](x: Scalar[T], what: String, where: String) raises -> Scalar[T]:
    """x, refused unless above 0, in the digits of its own width (-0.1 of a float32 word is "-0.1")."""
    if not (x > Scalar[T](0)):
        raise Error("ValueError: " + where + ": " + what + " must be positive, got " + String(x))
    return x


def astro_count(shape: List[Int]) -> Int:
    var n = 1
    for a in range(len(shape)):  # small-loop(an input's rank)
        n *= shape[a]
    return n


# ---------------------------------------------------------------------------------------------------- the item plan


@fieldwise_init
struct AstroPlan(Copyable, Movable):
    """The items of one call: their count, the shape of the item grid, and each input's word count and stride."""
    var n: Int
    var item_shape: List[Int]
    var counts: List[Int]
    var strides: List[Int]


def astro_plan(shapes: List[List[Int]], widths: List[Int], names: List[String], where: String) raises -> AstroPlan:
    """Each input's items (width 1: every element; width w: the last axis is w; width 9: the last two axes are
    (3, 3)); the call's item count is the largest, and every input has that many items or exactly one (a single
    item is broadcast). The item grid's shape is the first full input's leading axes."""
    var items = List[Int]()
    var ishapes = List[List[Int]]()
    var counts = List[Int]()
    for s in range(len(shapes)):  # small-loop(at most six inputs)
        var shape = shapes[s].copy()
        var w = widths[s]
        var rank = len(shape)
        var lead = rank
        if w == 9:
            if rank < 2 or shape[rank - 1] != 3 or shape[rank - 2] != 3:
                raise Error("ValueError: " + where + ": " + names[s] + " must have shape (..., 3, 3), got rank "
                            + String(rank))
            lead = rank - 2
        elif w > 1:
            if rank < 1 or shape[rank - 1] != w:
                raise Error("ValueError: " + where + ": " + names[s] + " must have shape (..., " + String(w)
                            + ")")
            lead = rank - 1
        var ish = List[Int]()
        for a in range(lead):  # small-loop(an input's rank)
            ish.append(shape[a])
        var c = astro_count(shape)
        counts.append(c)
        items.append(c // w)
        ishapes.append(ish^)
    var n = 1
    for s in range(len(items)):  # small-loop(at most six inputs)
        if items[s] > n:
            n = items[s]
    var first = -1
    var strides = List[Int]()
    for s in range(len(items)):  # small-loop(at most six inputs)
        if items[s] != n and items[s] != 1:
            raise Error("ValueError: " + where + ": " + names[s] + " has " + String(items[s])
                        + " items where the others have " + String(n) + " (give one item or as many as the others)")
        if items[s] == n and first < 0 and (n > 1 or len(ishapes[s]) > 0):
            first = s
        strides.append(widths[s] if items[s] == n and n > 1 else 0)
    var item_shape = List[Int]()
    if first >= 0:
        item_shape = ishapes[first].copy()
    return AstroPlan(n, item_shape^, counts^, strides^)


struct AstroConstants(Copyable, Movable):
    """The constants of a force that one call gives body by body, or as a number that lies on the device (astro/plan.mojo A
    FORCE'S CONSTANTS BODY BY BODY), in the order of their float words: empty for a call that gives each as one number."""
    #: OW_GIVEN and OW_EACH, and which lie on the device
    var given: Int
    var each: Int
    var lent: Int
    #: by constant given: its float word, name, address and shape
    var codes: List[Int]
    var names: List[String]
    var addresses: List[Int]
    var shapes: List[List[Int]]

    def __init__(out self):
        self.given = 0
        self.each = 0
        self.lent = 0
        self.codes = List[Int]()
        self.names = List[String]()
        self.addresses = List[Int]()
        self.shapes = List[List[Int]]()

    def take(mut self, code: Int, name: String, address: Int, shape: List[Int], lent: Bool):
        """Constant `code`, the array `name` of the call."""
        self.given |= 1 << code
        if lent:
            self.lent |= 1 << code
        self.codes.append(code)
        self.names.append(name.copy())
        self.addresses.append(address)
        self.shapes.append(shape.copy())

    def write(self, mut p: List[Int], n: Int):
        """The header's words of a call that has any, of `n` items."""
        p[OW_GIVEN] = self.given
        p[OW_EACH] = self.each
        var words = 0
        for j in range(len(self.codes)):  # small-loop(the constants given)
            words += n if (self.each >> self.codes[j]) & 1 != 0 else 1
        p[W_CNT + ASTRO_CONSTANTS_SLOT] = words
        p[W_LENT] |= self.lent << ASTRO_SLOTS


def astro_plan_bodies(shapes: List[List[Int]], widths: List[Int], names: List[String], mut c: AstroConstants,
                      where: String) raises -> AstroPlan:
    """`astro_plan` of a call whose constants `c` may be arrays: each is an input of width 1 beside the others, so it has as
    many items as they have or one for all, and one orbit with many constants is as many orbits. An array of one number leaves
    the answer's shape as a number does."""
    if c.given == 0:
        return astro_plan(shapes, widths, names, where)
    var own = len(shapes)
    var all_shapes = shapes.copy()
    var all_widths = widths.copy()
    var all_names = names.copy()
    for j in range(len(c.codes)):  # small-loop(the constants given)
        all_shapes.append(List[Int]() if astro_count(c.shapes[j]) == 1 else c.shapes[j].copy())
        all_widths.append(1)
        all_names.append(c.names[j].copy())
    var plan = astro_plan(all_shapes, all_widths, all_names, where)
    var counts = List[Int]()
    var strides = List[Int]()
    for s in range(len(all_shapes)):  # small-loop(the inputs and the constants)
        if s < own:
            counts.append(plan.counts[s])
            strides.append(plan.strides[s])
        elif plan.strides[s] != 0:
            c.each |= 1 << c.codes[s - own]
    return AstroPlan(plan.n, plan.item_shape.copy(), counts^, strides^)


def _astro_check_size(shape: List[Int], where: String) raises:
    var n = astro_count(shape)
    if n > ASTRO_MAX_ELEMENTS:
        raise Error("ValueError: " + where + ": the output would have " + String(n) + " elements; at most "
                    + String(ASTRO_MAX_ELEMENTS) + " are supported")


def astro_out_shape(plan: AstroPlan, w: Int, where: String) raises -> List[Int]:
    """A float32 output of the item grid times the width (width 9: (3, 3)); an empty grid of width 1 is one
    element. Refused above ASTRO_MAX_ELEMENTS words."""
    var shape = plan.item_shape.copy()
    if w == 9:
        shape.append(3)
        shape.append(3)
    elif w > 1:
        shape.append(w)
    if len(shape) == 0:
        shape.append(1)
    _astro_check_size(shape, where)
    return shape^


def astro_trajectory_shape(plan: AstroPlan, t_count: Int, where: String) raises -> List[Int]:
    """A (bodies..., T, 3) float32 output, refused above ASTRO_MAX_ELEMENTS words."""
    var shape = plan.item_shape.copy()
    shape.append(t_count)
    shape.append(3)
    _astro_check_size(shape, where)
    return shape^


# ---------------------------------------------------------------------------------------------------- header words


def astro_blank() -> List[Int]:
    return List[Int](length=W_LEN, fill=0)


def astro_floats() -> List[Float64]:
    return List[Float64](length=F_LEN, fill=0.0)


def astro_header_head(mut p: List[Int], n: Int, nin: Int, nout: Int):
    """The item count and slot counts of a call (no scratch slot)."""
    p[W_N] = n
    p[W_NIN] = nin
    p[W_NOUT] = nout
    p[W_NSCR] = 0


def astro_header_slot(mut p: List[Int], slot: Int, count: Int, stride: Int):
    """One slot's word count and per-item stride."""
    p[W_CNT + slot] = count
    p[W_STR + slot] = stride


def astro_header_scratch(mut p: List[Int], n: Int, slot: Int, words: Int = ASTRO_WS):
    """The scratch slot of a propagation method (`words` per item), after the inputs and outputs."""
    p[W_NSCR] = words
    astro_header_slot(p, slot, n * words, words)


def astro_words(var p: List[Int], plan: AstroPlan, out_widths: List[Int]) -> List[Int]:
    """The header words of the call (items, slot counts and strides) over the operation's own words in `p`."""
    var nin = len(plan.counts)
    astro_header_head(p, plan.n, nin, len(out_widths))
    for s in range(nin):  # small-loop(at most six inputs)
        astro_header_slot(p, s, plan.counts[s], plan.strides[s])
    for o in range(len(out_widths)):  # small-loop(at most six outputs)
        astro_header_slot(p, nin + o, plan.n * out_widths[o], out_widths[o])
    return p^


def astro_scratch(op: Int) -> Int:
    """The scratch words a body of a propagation takes (0: the closed form has none)."""
    if op == ASTRO_OP_KEPLER_PROPAGATE:
        return 0
    return orbit_ivs_scratch(op) if astro_is_ivs(op) else ASTRO_WS


def astro_orbit_words(var p: List[Int], plan: AstroPlan, t_count: Int, scratch: Int) -> List[Int]:
    """The header of a propagation: r0 and v0 (width 3), the shared times (stride 0), r and v (T x 3 per body),
    and the scratch slot when the method has one (`scratch` words a body)."""
    astro_header_head(p, plan.n, 3, 2)
    astro_header_slot(p, 0, plan.counts[0], plan.strides[0])
    astro_header_slot(p, 1, plan.counts[1], plan.strides[1])
    astro_header_slot(p, 2, t_count, 0)
    astro_header_slot(p, 3, plan.n * 3 * t_count, 3 * t_count)
    astro_header_slot(p, 4, plan.n * 3 * t_count, 3 * t_count)
    p[OW_T] = t_count
    if scratch > 0:
        astro_header_scratch(p, plan.n, 5, scratch)
    return p^


# ---------------------------------------------------------------------------------------------------- attitude


def astro_euler_seq(seq: String, where: String, mut p: List[Int]) raises -> Int:
    """SciPy's sequence rules: 1 to 3 axes, all of 'xyz' (extrinsic) or all of 'XYZ' (intrinsic), consecutive axes
    different. Writes the axis words and the extrinsic word; returns the axis count."""
    var n = seq.byte_length()
    if n < 1 or n > 3:
        raise Error("ValueError: " + where + ": Expected axis specification to be a non-empty string of upto 3"
                    + " characters, got " + seq)
    var bytes = seq.as_bytes()
    var lower = 0
    var upper = 0
    var axes = List[Int]()
    for k in range(n):  # small-loop(at most 3 characters)
        var c = Int(bytes[k])
        if c >= 120 and c <= 122:  # 'x', 'y', 'z'
            lower += 1
            axes.append(c - 120)
        elif c >= 88 and c <= 90:  # 'X', 'Y', 'Z'
            upper += 1
            axes.append(c - 88)
        else:
            raise Error("ValueError: " + where + ": Expected axes from `seq` to be from ['x', 'y', 'z'] or"
                        + " ['X', 'Y', 'Z'], got " + seq)
    if lower != 0 and upper != 0:
        raise Error("ValueError: " + where + ": Expected axes from `seq` to be from ['x', 'y', 'z'] or"
                    + " ['X', 'Y', 'Z'], got " + seq)
    for k in range(1, n):  # small-loop(at most 3 characters)
        if axes[k] == axes[k - 1]:
            raise Error("ValueError: " + where + ": Expected consecutive axes to be different, got " + seq)
    while len(axes) < 3:  # small-loop(at most 2 unused axis words)
        axes.append(0)
    p[OW_AXI] = axes[0]
    p[OW_AXJ] = axes[1]
    p[OW_AXK] = axes[2]
    p[OW_EXTRINSIC] = 1 if lower != 0 else 0
    p[OW_NAXES] = n
    return n


def astro_euler_check_three(nax: Int, where: String) raises:
    """quaternion_to_euler takes exactly three axes."""
    if nax != 3:
        raise Error("ValueError: " + where + ": Expected 3 axes, got " + String(nax) + ".")


# ---------------------------------------------------------------------------------------------------- geodesy, Kepler


def astro_vincenty_check_iter(it: Int, where: String) raises -> Int:
    if it < 1 or it > 100000:
        raise Error("ValueError: " + where + ": max_iter must be between 1 and 100000, got " + String(it))
    return it


def astro_kepler_check_iter(it: Int, where: String) raises -> Int:
    if it < 1 or it > 1000:
        raise Error("ValueError: " + where + ": newton_iterations must be between 1 and 1000, got " + String(it))
    return it


# ---------------------------------------------------------------------------------------------------- propagation


def astro_check_times_rank(rank: Int, what: String, where: String) raises:
    """The output times: one axis (a single number is one time)."""
    if rank > 1:
        raise Error("ValueError: " + where + ": " + what + " must be one-dimensional")


def astro_method(m: String, where: String) raises -> Int:
    """The propagation operation of a `method` name."""
    if m == "RK45":
        return ASTRO_OP_PROPAGATE_RK45
    if m == "RK4":
        return ASTRO_OP_PROPAGATE_RK4
    if m == "leapfrog":
        return ASTRO_OP_PROPAGATE_LEAPFROG
    if m == "yoshida4":
        return ASTRO_OP_PROPAGATE_YOSHIDA4
    if m == "RK23":
        return ASTRO_OP_PROPAGATE_RK23
    if m == "DOP853":
        return ASTRO_OP_PROPAGATE_DOP853
    if m == "Radau":
        return ASTRO_OP_PROPAGATE_RADAU
    if m == "BDF":
        return ASTRO_OP_PROPAGATE_BDF
    if m == "LSODA":
        return ASTRO_OP_PROPAGATE_LSODA
    raise Error("ValueError: " + where + ": method must be 'RK45', 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA', 'RK4', "
                + "'leapfrog' or 'yoshida4', got '" + m + "'")


def astro_force(m: String, where: String) raises -> Int:
    """The force model code of a `force_model` name."""
    if m == "two_body":
        return ASTRO_FORCE_TWO_BODY
    if m == "j2":
        return ASTRO_FORCE_J2
    if m == "drag":
        return ASTRO_FORCE_DRAG
    if m == "j2_drag":
        return ASTRO_FORCE_J2_DRAG
    raise Error("ValueError: " + where + ": force_model must be 'two_body', 'j2', 'drag' or 'j2_drag', got '" + m
                + "'")


def astro_fixed_step(op: Int) -> Bool:
    """RK4, leapfrog and Yoshida 4 take the caller's fixed step dt; solve_ivp's methods choose their own."""
    return op != ASTRO_OP_PROPAGATE_RK45 and not astro_is_ivs(op)


def astro_check_atol(atol: Float64, where: String) raises:
    if atol < 0.0:
        raise Error("ValueError: " + where + ": atol must be non-negative")


def astro_max_steps_word(max_steps: Int, where: String) raises -> Int:
    """max_steps refused below 1, as an Int32-range word."""
    if max_steps < 1:
        raise Error("ValueError: " + where + ": max_steps must be at least 1")
    return min(max_steps, 2147483647)


def astro_check_drag(force: Int, op: Int, ballistic: Bool, bc: Float64, where: String) raises:
    """A non-negative ballistic coefficient; no velocity-dependent drag under a symplectic method."""
    if bc < 0.0:
        raise Error("ValueError: " + where + ": ballistic_coefficient must be non-negative")
    var drag = force == ASTRO_FORCE_DRAG or force == ASTRO_FORCE_J2_DRAG or (ballistic and bc > 0.0)
    if drag and (op == ASTRO_OP_PROPAGATE_LEAPFROG or op == ASTRO_OP_PROPAGATE_YOSHIDA4):
        raise Error("ValueError: " + where + ": the symplectic methods ('leapfrog', 'yoshida4') need a force that"
                    + " depends on position only; drag depends on velocity: use 'RK45' or 'RK4'")


def astro_check_fixed_span(te_addr: Int, t_count: Int, t0: Float64, dt: Float64, where: String) raises:
    """Every interval's step count is an Int32-range word in the kernel (its ceil is taken on float32 words): the
    span from t0 to the last output time over dt stays at or below 2e9."""
    var last = Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=te_addr)[unsafe_offset=t_count - 1])
    if (last - t0) / dt > 2.0e9:
        raise Error("ValueError: " + where + ": the span of t_eval needs more than 2e9 steps of dt")
