"""Source check of the core: `identical_mul` is defined ONCE, in checks/numerics.mojo, and no `pinned_mul` exists.

lane/dedupe-pinned-mul (DEVIATION 5904): fifteen copies once stood beside it (nine by hand, six generated into
mamba/host/gen/), of which three were compared with anything; a copy that drifted would have sent a card diff hunting
through fifteen files. Every tracked Mojo file is read, generated ones included. Restored 2026-12-08 (old-python-core
r4 F) from tools/test_lane_select.py (deleted at 468fe86fe8; last holder 838ad63a2e), same rule and words, without
the old-package selector it sat beside. Pure Python, reads git ls-files only.
"""
import os
import re
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAT = re.compile(r"^\s*(?:@\w+\s+)*(?:def|fn)\s+(pinned_mul|identical_mul)\s*[\[(]", re.M)


def definitions(repo=ROOT):
    """{name: [relative paths]} of every `pinned_mul` / `identical_mul` definition in tracked Mojo files."""
    files = subprocess.check_output(["git", "ls-files", "*.mojo", "*.🔥"], cwd=repo, text=True).split()
    found = {}
    for rel in files:
        try:
            with open(os.path.join(repo, rel), encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except FileNotFoundError:
            continue
        for m in PAT.finditer(text):
            # named import-root-relative under src/ (the Mojo import root, 2026-12-09)
            found.setdefault(m.group(1), []).append(rel[len("src/"):] if rel.startswith("src/") else rel)
    return found


class PinnedProductOneDefinition(unittest.TestCase):
    def test_the_pinned_product_has_one_definition(self):
        found = definitions()
        self.assertNotIn("pinned_mul", found,
                         "a `pinned_mul` definition came back; call checks.numerics.identical_mul: "
                         + ", ".join(found.get("pinned_mul", [])))
        self.assertEqual(found.get("identical_mul"), ["checks/numerics.mojo"],
                         "identical_mul must be defined once, in checks/numerics.mojo: "
                         + repr(found.get("identical_mul")))

    def test_the_pattern_catches_a_second_definition(self):
        # The rule's own perturbation: a decorated or parametric second copy is a definition; a call is not.
        self.assertEqual(PAT.findall("@always_inline\ndef identical_mul(a: Float32, b: Float32) -> Float32:\n"),
                         ["identical_mul"])
        self.assertEqual(PAT.findall("fn pinned_mul[W: Int](a: Float32) -> Float32:\n"), ["pinned_mul"])
        self.assertEqual(PAT.findall("    var y = identical_mul(a, b)\n"), [])


if __name__ == "__main__":
    unittest.main()
