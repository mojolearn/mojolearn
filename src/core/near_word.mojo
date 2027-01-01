# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HOW FAR A WORD IS FROM ANOTHER, AND THE NEAREST OF SEVERAL: what a refusal suggests for a name that is none (lane w1353). One body
for the catalog's refusals (catalog/describe.mojo) and a refusal's own fields (core/error_identifiers.mojo). A leaf over the
standard library; refusal paths only, serial: a few names of a few letters. No state."""


def word_distance(a: String, b: String) -> Int:
    """The least number of letters put in, left out or changed that makes `a` into `b`, letter case apart. Refusals only."""
    var low_a = a.lower()
    var low_b = b.lower()
    var x = low_a.as_bytes()
    var y = low_b.as_bytes()
    var row = List[Int](capacity=len(y) + 1)
    for j in range(len(y) + 1):  # small-loop(one name's letters)
        row.append(j)
    for i in range(len(x)):  # small-loop(one name's letters)
        var corner = row[0]
        row[0] = i + 1
        for j in range(len(y)):  # small-loop(one name's letters)
            var above = row[j + 1]
            var changed = corner + (0 if x[i] == y[j] else 1)
            row[j + 1] = min(min(above, row[j]) + 1, changed)
            corner = above
    return row[len(y)]


def near_word(given: String, words: List[String]) -> String:
    """The word of `words` that `given` was most likely meant to be, the first of equally near ones; "" where none is near. Near is
    a distance of at most a third of the longer word's letters (one letter at least), or, from three letters on, one being the
    beginning of the other ("tolerance" and "tol")."""
    var low = given.lower()
    if low.byte_length() == 0:
        return String("")
    var best = -1
    var least = 0
    for k in range(len(words)):  # small-loop(the words an argument takes, or an operation's arguments)
        var word = words[k].lower()
        var longer = max(low.byte_length(), word.byte_length())
        var shorter = min(low.byte_length(), word.byte_length())
        if shorter == 0:
            continue
        var far = word_distance(low, word)
        var begins = shorter >= 3 and (low.startswith(word) or word.startswith(low))
        if far > max(longer // 3, 1) and not begins:
            continue
        if best < 0 or far < least:
            best = k
            least = far
    return words[best].copy() if best >= 0 else String("")
