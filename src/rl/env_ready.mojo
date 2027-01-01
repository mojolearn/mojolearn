# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE READY ENVIRONMENTS of rl.make, by the names and the constants Gymnasium gives the classic control problems, each written as the plans a caller's own
programs are lowered to (usermodel/packing.mojo), so that nothing but these formulas is theirs.

  CartPole-v1                 a pole on a cart, actions 0 and 1 a force of -10 and 10 (A. Barto, R. Sutton and C. Anderson, 1983), Euler steps of 0.02
  Pendulum-v1                 a pendulum to swing up by a torque in [-2, 2], steps of 0.05; seen as cos, sin and the speed
  MountainCar-v0              a car in a valley, actions 0, 1 and 2 (A. Moore, 1990)
  MountainCarContinuous-v0    the same by a force in [-1, 1]

A CONDITION is a number that is 1 where another is above 0 and 0 elsewhere (`gate`): x 10^30 held to [0, 1]. Host, once an environment; no state."""
from autograd.program_literals import ProgramLiterals
from rl.env import RlEnv, RlProgram, rl_env_made
from usermodel.packing import plan_begun, plan_ended, plan_instruction
from usermodel.words import UO_ABS, UO_ADD, UO_COPY, UO_COS, UO_DIV, UO_MAX, UO_MIN, UO_MUL, UO_SCALE, UO_SIN, UO_SUB

comptime _PI = 3.141592653589793


struct _Pen(Movable):
    """A program of single numbers being written: each call answers the word its value lies in, which the next ones take."""

    var made: RlProgram
    var constants: List[Float64]
    var at: Int

    def __init__(out self, sizes: List[Int]):
        var slots = List[Int]()
        var plan = plan_begun(sizes, slots)
        self.made = RlProgram(plan^, ProgramLiterals())
        self.constants = List[Float64]()
        self.at = slots[len(sizes)]

    def put(mut self, op: Int, a: Int, b: Int = 0, f: Float64 = 0.0) -> Int:
        var dst = self.at
        self.at += 1
        plan_instruction(self.made.plan, op, dst, a, b, 1, 1, 0, 0, 0, 0, 0, Float32(f))
        if Float64(Float32(f)) != f:
            self.made.wide.at.append(len(self.made.plan) - 1)
            self.made.wide.value.append(f)
        return dst

    def number(mut self, value: Float64) -> Int:
        """A constant."""
        self.constants.append(value)
        return -len(self.constants)

    def add(mut self, a: Int, b: Int) -> Int:
        return self.put(UO_ADD, a, b)

    def less(mut self, a: Int, b: Int) -> Int:
        return self.put(UO_SUB, a, b)

    def times(mut self, a: Int, b: Int) -> Int:
        return self.put(UO_MUL, a, b)

    def scaled(mut self, a: Int, f: Float64) -> Int:
        return self.put(UO_SCALE, a, 0, f)

    def moved(mut self, a: Int, slope: Int, step: Float64) -> Int:
        """a + step slope."""
        var by = self.scaled(slope, step)
        return self.add(a, by)

    def held(mut self, a: Int, least: Float64, most: Float64) -> Int:
        """a held to [least, most]."""
        var low = self.number(least)
        var high = self.number(most)
        var above = self.put(UO_MAX, a, low)
        return self.put(UO_MIN, above, high)

    def gate(mut self, a: Int) -> Int:
        """1 where a is above 0, else 0."""
        var wide = self.scaled(a, 1e30)
        return self.held(wide, 0.0, 1.0)

    def over(mut self, a: Int, bound: Float64) -> Int:
        """|a| - bound."""
        var size = self.put(UO_ABS, a)
        var most = self.number(bound)
        return self.less(size, most)

    def ended(mut self, values: List[Int]) -> RlProgram:
        """The program whose answer is these values side by side."""
        var first = self.at
        for k in range(len(values)):  # small-loop(the answer's numbers)
            _ = self.put(UO_COPY, values[k])
        var words = List[Float32]()
        for k in range(len(self.constants)):  # small-loop(the constants)
            words.append(Float32(self.constants[k]))
        var consts = len(self.made.plan)
        plan_ended(self.made.plan, first, self.at, 1, len(values), words)
        for k in range(len(self.constants)):  # small-loop(the constants)
            if Float64(words[k]) != self.constants[k]:
                self.made.wide.at.append(consts + k)
                self.made.wide.value.append(self.constants[k])
        var whole = RlProgram()
        swap(whole, self.made)
        return whole^


def _spread(lows: List[Float64], highs: List[Float64]) -> RlProgram:
    """A reset: each number of the state uniform between its bounds; of equal bounds, the bound."""
    var pen = _Pen([len(lows)])
    var values = List[Int]()
    for k in range(len(lows)):  # small-loop(the state's numbers)
        var wide = pen.scaled(k, highs[k] - lows[k])
        var low = pen.number(lows[k])
        values.append(pen.add(wide, low))
    return pen.ended(values)


def _cart_pole(limit: Int, where: String) raises -> RlEnv:
    # the state x, x', theta, theta', word 4 the action
    var pen = _Pen([4, 1])
    var push = pen.scaled(4, 20.0)
    var ten = pen.number(10.0)
    var force = pen.less(push, ten)
    var cos = pen.put(UO_COS, 2)
    var sin = pen.put(UO_SIN, 2)
    var spin = pen.times(3, 3)
    var whirl = pen.times(spin, sin)
    var thrown = pen.moved(force, whirl, 0.05)          # the pole's mass 0.1 times half its length 0.5
    var temp = pen.scaled(thrown, 1.0 / 1.1)            # over both masses
    var pull = pen.scaled(sin, 9.8)
    var drag = pen.times(cos, temp)
    var turn = pen.less(pull, drag)
    var square = pen.times(cos, cos)
    var part = pen.scaled(square, 0.1 / 1.1)
    var four = pen.number(4.0 / 3.0)
    var rest = pen.less(four, part)
    var arm = pen.scaled(rest, 0.5)
    var spun = pen.put(UO_DIV, turn, arm)
    var back = pen.times(spun, cos)
    var slid = pen.moved(temp, back, -0.05 / 1.1)
    var x = pen.moved(0, 1, 0.02)
    var v = pen.moved(1, slid, 0.02)
    var angle = pen.moved(2, 3, 0.02)
    var rate = pen.moved(3, spun, 0.02)
    var far = pen.over(x, 2.4)
    var tilted = pen.over(angle, 12.0 * 2.0 * _PI / 360.0)
    var end = pen.put(UO_MAX, far, tilted)
    var one = pen.number(1.0)
    var step = pen.ended([x, v, angle, rate, one, end])
    var reset = _spread([-0.05, -0.05, -0.05, -0.05], [0.05, 0.05, 0.05, 0.05])
    return rl_env_made(step, reset, RlProgram(), 2, List[Float64](), List[Float64](), limit if limit > 0 else 500, where)


def _pendulum(limit: Int, where: String) raises -> RlEnv:
    # the state theta in [-pi, pi] and theta', word 2 the torque
    var pen = _Pen([2, 1])
    var torque = pen.held(2, -2.0, 2.0)
    var sin = pen.put(UO_SIN, 0)
    var pull = pen.scaled(sin, 15.0)                    # 3 g / (2 l), g = 10
    var slope = pen.moved(pull, torque, 3.0)            # 3 / (m l^2)
    var free = pen.moved(1, slope, 0.05)
    var rate = pen.held(free, -8.0, 8.0)
    var angle = pen.moved(0, rate, 0.05)
    # (a step turns by at most 0.4, so one turn brings the angle back into its interval)
    var half = pen.number(_PI)
    var past = pen.less(angle, half)
    var above = pen.gate(past)
    var turned = pen.moved(angle, above, -2.0 * _PI)
    var short = pen.scaled(angle, -1.0)
    var under = pen.less(short, half)
    var below = pen.gate(under)
    var wrapped = pen.moved(turned, below, 2.0 * _PI)
    var a = pen.times(0, 0)
    var b = pen.times(1, 1)
    var t = pen.times(torque, torque)
    var ab = pen.moved(a, b, 0.1)
    var cost = pen.moved(ab, t, 0.001)
    var reward = pen.scaled(cost, -1.0)
    var never = pen.number(0.0)
    var step = pen.ended([wrapped, rate, reward, never])
    var look = _Pen([2])
    var c = look.put(UO_COS, 0)
    var s = look.put(UO_SIN, 0)
    var see = look.ended([c, s, 1])
    var reset = _spread([-_PI, -1.0], [_PI, 1.0])
    return rl_env_made(step, reset, see, 0, [-2.0], [2.0], limit if limit > 0 else 200, where)


def _mountain_car(continuous: Bool, limit: Int, where: String) raises -> RlEnv:
    # the state position and velocity, word 2 the action
    var pen = _Pen([2, 1])
    var force: Int
    if continuous:
        var held = pen.held(2, -1.0, 1.0)
        force = pen.scaled(held, 0.0015)
    else:
        var one = pen.number(1.0)
        var side = pen.less(2, one)
        force = pen.scaled(side, 0.001)
    var three = pen.scaled(0, 3.0)
    var hill = pen.put(UO_COS, three)
    var pushed = pen.add(1, force)
    var free = pen.moved(pushed, hill, -0.0025)
    var speed = pen.held(free, -0.07, 0.07)
    var raw = pen.add(0, speed)
    var place = pen.held(raw, -1.2, 0.6)
    # the left wall stops the car (at it counts as behind it, as at the goal below)
    var wall = pen.number(-1.2 + 1e-9)
    var behind = pen.less(wall, raw)
    var hit = pen.gate(behind)
    var lost = pen.times(hit, speed)
    var kept = pen.less(speed, lost)
    # (at the goal counts as past it: 10^-9 is below a position's own float32 rounding)
    var goal = pen.number((0.45 if continuous else 0.5) - 1e-9)
    var end = pen.less(place, goal)
    var reward: Int
    if continuous:
        var there = pen.gate(end)
        var prize = pen.scaled(there, 100.0)
        var spent = pen.times(2, 2)
        reward = pen.moved(prize, spent, -0.1)
    else:
        reward = pen.number(-1.0)
    var step = pen.ended([place, kept, reward, end])
    var reset = _spread([-0.6, 0.0], [-0.4, 0.0])
    if continuous:
        return rl_env_made(step, reset, RlProgram(), 0, [-1.0], [1.0], limit if limit > 0 else 999, where)
    return rl_env_made(step, reset, RlProgram(), 3, List[Float64](), List[Float64](), limit if limit > 0 else 200, where)


def rl_env_ready(which: Int, limit: Int, where: String) raises -> RlEnv:
    """The environment of the schema's word number `which`; `limit` 0: its own time limit."""
    if which == 0:
        return _cart_pole(limit, where)
    if which == 1:
        return _pendulum(limit, where)
    return _mountain_car(which == 3, limit, where)
