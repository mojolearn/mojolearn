# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The equation of an ONNX Einsum node (lane onnx-ops-3, 2026-11-29): its grammar and the shapes it gives.

`einsum_spec(equation, shapes)` reads NumPy's / ONNX's grammar: comma-separated terms of letters (a-z, A-Z), each
term may hold one ellipsis "..." standing for the axes its letters leave, an optional "->" and output term; spaces
are ignored. Without "->" the output is the ellipsis axes, then every letter that appears exactly once, in ASCII
order (NumPy's implicit mode). Ellipsis axes broadcast right-aligned across the terms (a size 1 against n). A
letter repeated within one term is a diagonal of those axes (equal sizes). Each axis is a label: a letter's ASCII
code, or ELLIPSIS_LABEL + k for the k-th ellipsis axis counted from the right.

The lowering (autograd/import_lower.mojo `_Low._einsum`) contracts the terms left to right, one batched matmul per
pair (a fixed contraction order); this module holds only description: labels and sizes."""
# cpu-route: model graph lowered on the host (an equation's letters and an operand's axes).

comptime ELLIPSIS_LABEL = 1000


struct EinsumSpec(Movable):
    """The labels of each operand's axes (ellipsis expanded), the output's, and each label's broadcast size."""
    var terms: List[List[Int]]
    var out: List[Int]
    var label: List[Int]   # the labels with a size, in first-seen order
    var size: List[Int]    # their broadcast sizes

    def __init__(out self):
        self.terms = List[List[Int]]()
        self.out = List[Int]()
        self.label = List[Int]()
        self.size = List[Int]()

    def size_of(self, lab: Int) raises -> Int:
        for i in range(len(self.label)):  # cpu-route: model graph lowered on the host (an equation's labels)
            if self.label[i] == lab:
                return self.size[i]
        raise Error("Einsum: label " + String(lab) + " has no size")

    def _put(mut self, lab: Int, d: Int, eq: String) raises:
        for i in range(len(self.label)):  # cpu-route: model graph lowered on the host (an equation's labels)
            if self.label[i] == lab:
                if self.size[i] == d or d == 1:
                    return
                if self.size[i] == 1:
                    self.size[i] = d
                    return
                raise Error("Einsum " + eq + ": an index has sizes " + String(self.size[i]) + " and " + String(d))
        self.label.append(lab)
        self.size.append(d)


def _is_letter(c: Int) -> Bool:
    return (c >= 97 and c <= 122) or (c >= 65 and c <= 90)


def _count_in(v: List[Int], x: Int) -> Int:
    var n = 0
    for i in range(len(v)):  # cpu-route: model graph lowered on the host (a term's labels)
        if v[i] == x:
            n += 1
    return n


def einsum_spec(equation: String, shapes: List[List[Int]]) raises -> EinsumSpec:
    """The spec of `equation` over operands of `shapes` (this module's docstring); a plain Error names what is not
    an equation of that grammar or does not fit the shapes."""
    var spec = EinsumSpec()
    var b = equation.as_bytes()
    var chars = List[Int]()
    for i in range(len(b)):  # cpu-route: model graph lowered on the host (the equation's characters)
        if Int(b[i]) != 32:
            chars.append(Int(b[i]))
    # the terms, as character lists; -1 marks an ellipsis, -2 the arrow
    var lhs = List[List[Int]]()
    var cur = List[Int]()
    var rhs = List[Int]()
    var has_arrow = False
    var i = 0
    while i < len(chars):  # cpu-route: model graph lowered on the host (the equation's characters)
        var c = chars[i]
        if c == 46:
            if i + 2 >= len(chars) or chars[i + 1] != 46 or chars[i + 2] != 46:
                raise Error("Einsum '" + equation + "': a '.' that is not part of '...'")
            if has_arrow:
                rhs.append(-1)
            else:
                cur.append(-1)
            i += 3
            continue
        if c == 45:
            if has_arrow or i + 1 >= len(chars) or chars[i + 1] != 62:
                raise Error("Einsum '" + equation + "': a '-' that is not one '->'")
            lhs.append(cur^)
            cur = List[Int]()
            has_arrow = True
            i += 2
            continue
        if c == 44:
            if has_arrow:
                raise Error("Einsum '" + equation + "': a ',' in the output term")
            lhs.append(cur^)
            cur = List[Int]()
            i += 1
            continue
        if not _is_letter(c):
            raise Error("Einsum '" + equation + "': the character '" + chr(c) + "' is not a letter")
        if has_arrow:
            rhs.append(c)
        else:
            cur.append(c)
        i += 1
    if not has_arrow:
        lhs.append(cur^)
    if len(lhs) != len(shapes):
        raise Error("Einsum '" + equation + "' names " + String(len(lhs)) + " operands, the node has "
                    + String(len(shapes)))
    # each term's labels, its ellipsis expanded to the axes its letters leave
    var ell_max = 0
    for t in range(len(lhs)):  # cpu-route: model graph lowered on the host (the operands)
        var n_ell = _count_in(lhs[t], -1)
        if n_ell > 1:
            raise Error("Einsum '" + equation + "': operand " + String(t) + " holds two ellipses")
        var letters = len(lhs[t]) - n_ell
        var rank = len(shapes[t])
        var e = rank - letters
        if (n_ell == 0 and e != 0) or e < 0:
            raise Error("Einsum '" + equation + "': operand " + String(t) + " of rank " + String(rank)
                        + " does not match its term")
        if e > ell_max:
            ell_max = e
        var labs = List[Int]()
        for j in range(len(lhs[t])):  # cpu-route: model graph lowered on the host (a term's characters)
            if lhs[t][j] == -1:
                var k = e - 1
                while k >= 0:  # cpu-route: model graph lowered on the host (the ellipsis axes)
                    labs.append(ELLIPSIS_LABEL + k)
                    k -= 1
            else:
                labs.append(lhs[t][j])
        for j in range(len(labs)):  # cpu-route: model graph lowered on the host (one per axis)
            spec._put(labs[j], shapes[t][j], equation)
        spec.terms.append(labs^)
    # repeated letters within a term (diagonals) need equal sizes
    for t in range(len(spec.terms)):  # cpu-route: model graph lowered on the host (the operands)
        for j in range(len(spec.terms[t])):  # cpu-route: model graph lowered on the host (a term's labels)
            for q in range(j + 1, len(spec.terms[t])):  # cpu-route: model graph lowered on the host (a term's labels)
                if spec.terms[t][j] == spec.terms[t][q] and shapes[t][j] != shapes[t][q]:
                    raise Error("Einsum '" + equation + "': a diagonal of axes of sizes " + String(shapes[t][j])
                                + " and " + String(shapes[t][q]))
    if has_arrow:
        var n_ell = _count_in(rhs, -1)
        if n_ell > 1:
            raise Error("Einsum '" + equation + "': the output holds two ellipses")
        for j in range(len(rhs)):  # cpu-route: model graph lowered on the host (the output's characters)
            if rhs[j] == -1:
                var k = ell_max - 1
                while k >= 0:  # cpu-route: model graph lowered on the host (the ellipsis axes)
                    spec.out.append(ELLIPSIS_LABEL + k)
                    k -= 1
                continue
            if _count_in(rhs, rhs[j]) > 1:
                raise Error("Einsum '" + equation + "': the output repeats '" + chr(rhs[j]) + "'")
            var seen = False
            for t in range(len(spec.terms)):  # cpu-route: model graph lowered on the host (the operands)
                if _count_in(spec.terms[t], rhs[j]) > 0:
                    seen = True
            if not seen:
                raise Error("Einsum '" + equation + "': the output's '" + chr(rhs[j]) + "' is in no operand")
            spec.out.append(rhs[j])
        if n_ell == 0 and ell_max > 0:
            pass  # the ellipsis axes are summed (NumPy's rule for an output without '...')
    else:
        var k = ell_max - 1
        while k >= 0:  # cpu-route: model graph lowered on the host (the ellipsis axes)
            spec.out.append(ELLIPSIS_LABEL + k)
            k -= 1
        for c in range(65, 123):  # cpu-route: model graph lowered on the host (the letters, in ASCII order)
            if not _is_letter(c):
                continue
            var total = 0
            for t in range(len(spec.terms)):  # cpu-route: model graph lowered on the host (the operands)
                total += _count_in(spec.terms[t], c)
            if total == 1:
                spec.out.append(c)
    return spec^


def einsum_out_shape(spec: EinsumSpec) raises -> List[Int]:
    var out = List[Int]()
    for j in range(len(spec.out)):  # cpu-route: model graph lowered on the host (the output's axes)
        out.append(spec.size_of(spec.out[j]))
    return out^
