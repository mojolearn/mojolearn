# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SLOPES OF A PROGRAM THAT CALLS THE LIBRARY, AS A PROGRAM (lane w1265, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (g)). The
derivative of an integral in a number its integrand reads is the same function of the integrand's own derivative, so a derivative rule asks
that function over a program that answers it (optimize/program_slopes.mojo). The point evaluator's programs have such a program, written node by
node; one that calls a function of the library has not: a call has no reverse sweep to write. It has its PULL. So the derived program is a
FORM of the saved one, the list [form, path] a UserObjective takes, and the family that evaluates it at many points answers each by one pull
of the saved program (optimize/points_asked_run.mojo): no second program is made, no file written.

For a program f of m values over N numbers v, its inputs one behind another, the form's word `slopes <i> <first> <count> <about>` is
  the inputs    f's own; with i = -1 one more, u, of m values; with about = 2 then one more, c, of `count` values
  the answers   for j = first .. first + count - 1 (a j past the last number: 0) the slope d f_i / d v_j, or with i = -1 sum_e u_e d f_e / d v_j;
                times v_j with about = 1, times (v_j - c_j) with about = 2
which are optimize/program_slopes.mojo's six derived programs, by the same words.

A leaf: host words, read once a call. No state."""

comptime FORM_WORD = "slopes"
#: what stands between a form's word and the path in a program's place: usermodel/replay.mojo `replay_place`'s, restated
comptime FORM_MARK = "\t"
comptime ABOUT_NONE = 0
comptime ABOUT_ZERO = 1
comptime ABOUT_CENTRE = 2


struct PointsForm(Copyable, Movable):
    """A form's numbers (module note); `on` False: no such form."""

    var on: Bool
    var seed: Int
    var first: Int
    var count: Int
    var about: Int

    def __init__(out self):
        self.on = False
        self.seed = 0
        self.first = 0
        self.count = 0
        self.about = ABOUT_NONE

    def weighed(self) -> Bool:
        """Whether an input holds the weights of the values."""
        return self.seed < 0


def points_form_word(seed: Int, first: Int, count: Int, about: Int) -> String:
    """The form's word."""
    return String(FORM_WORD) + " " + String(seed) + " " + String(first) + " " + String(count) + " " + String(about)


def points_form(word: String) -> PointsForm:
    """The form `word` names; `on` False for a word that names none (the forms of usermodel/lower.mojo among them)."""
    var made = PointsForm()
    var numbers = List[Int]()
    var bytes = word.as_bytes()
    var own = String(FORM_WORD)
    var head = own.as_bytes()
    if len(bytes) < len(head):
        return made^
    for k in range(len(head)):  # small-loop(a word's bytes)
        if bytes[k] != head[k]:
            return made^
    var at = len(head)
    while at < len(bytes):  # small-loop(a word's bytes: its four numbers, a space before each)
        if Int(bytes[at]) != 32:
            return made^
        at += 1
        var sign = 1
        if at < len(bytes) and Int(bytes[at]) == 45:
            sign = -1
            at += 1
        var value = 0
        var digits = 0
        while at < len(bytes) and Int(bytes[at]) >= 48 and Int(bytes[at]) <= 57:  # small-loop(a number's digits)
            value = 10 * value + Int(bytes[at]) - 48
            digits += 1
            at += 1
        if digits < 1 or digits > 9:
            return made^
        numbers.append(sign * value)
    if len(numbers) != 4 or numbers[0] < -1 or numbers[1] < 0 or numbers[2] < 1 or numbers[3] < 0 or numbers[3] > ABOUT_CENTRE:
        return made^
    made.on = True
    made.seed = numbers[0]
    made.first = numbers[1]
    made.count = numbers[2]
    made.about = numbers[3]
    return made^
