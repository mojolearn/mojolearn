# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ONE-LINE SUMMARY of a public name: the first sentence of its documentation in the schema.

One rule, read by everything that shows one line about an operation (the Python type stubs, python_stubs.py; the catalog,
tools/ops/gen_catalog.py), so the same operation is described in the same words everywhere.

    summary("K-means clustering. Lloyd's algorithm.")  ->  "K-means clustering."
"""
import re

#: what ends in a full stop inside a sentence
SHORT = {"e.g", "i.e", "vs", "cf", "al", "no", "nos", "fig", "eq", "eqs", "resp", "approx", "ch", "sec", "pp", "vol", "st"}


def summary(text):
    """The first sentence of `text` on one line: up to the first full stop, outside every bracket, that a space or nothing
    follows; the whole text when it holds no such end; "" for no text. (The next word may be in small letters:
    "..., float32. fun is a UserObjective".)"""
    text = " ".join((text or "").split())
    depth = 0
    for i, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch in ".!?" and depth == 0 and (i + 1 == len(text) or text[i + 1] == " "):
            word = text[:i].rsplit(" ", 1)[-1].lstrip("([")
            if ch != "." or not (word.lower() in SHORT or re.match(r"^[A-Z]$", word)):  # ("e.g.", an author's initial)
                return text[:i + 1]
    return text
