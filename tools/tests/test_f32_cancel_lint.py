"""Tooling tests for tools/f32_cancel_lint.py (CANCEL32): the astro ECEF difference and the mcrisk in-the-money price
of 2026-12-03/04 are flagged, their fixed forms are not, the one-pass variance is flagged. Pure Python."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import f32_cancel_lint as c32  # noqa: E402

SEAMS = '''
@always_inline
def pk_s(a: Float32, b: Float32) -> Float32:
    return ftz(ftz(a) - ftz(b))


@always_inline
def mc_m(a: Float32, b: Float32) -> Float32:
    """`a * b`."""
    return ftz(identical_mul(ftz(a), ftz(b)))


def geodetic_to_ecef(lat: Float32, lon: Float32, h: Float32, mut x: Float32, mut y: Float32, mut z: Float32):
    x = lat
'''


def found(body):
    files = [("s.mojo", SEAMS), ("t.mojo", body)]
    sub, mul, outs = c32.seam_names(files)
    return [(f["key"], f["rule"].split()[0]) for f in c32.scan_text("t.mojo", body, sub, mul, outs)]


class Cancel32Test(unittest.TestCase):

    def test_ecef_difference(self):
        # astro/geodesy.mojo to_local_item before e53f127be5
        body = '''
def to_local(lat0: Float32, lat: Float32) -> Float32:
    var x0 = Float32(0)
    var y0 = Float32(0)
    var z0 = Float32(0)
    geodetic_to_ecef(lat0, lat0, lat0, x0, y0, z0)
    var gx = Float32(0)
    var gy = Float32(0)
    var gz = Float32(0)
    geodetic_to_ecef(lat, lat, lat, gx, gy, gz)
    var x = gx
    return pk_s(x, x0)
'''
        self.assertEqual(found(body), [("x - x0", "same")])

    def test_closed_form_price(self):
        # mcrisk/bs.mojo bs_price_of before 0e02e0587f
        body = '''
def bs_price_of(c: BsCore) -> Float32:
    return mc_m(c.cp, pk_s(mc_m(c.sf, c.nd1), mc_m(c.kf, c.nd2)))
'''
        self.assertEqual(found(body), [("mc_m(c.sf, c.nd1) - mc_m(c.kf, c.nd2)", "one")])

    def test_a_seam_is_known_by_the_name_it_is_imported_by(self):
        # (mcrisk/arith.mojo and astro/math.mojo take core/pinned_scalar.mojo's operations by names of their own)
        body = '''
from core.pinned_scalar import (  # one flushed operation each
    pk_m as mc_m, pk_s as px_s, pk_a as mc_a,
)
# the difference given as given


def bs_price_of(c: BsCore) -> Float32:
    return px_s(mc_m(c.sf, c.nd1), mc_m(c.kf, c.nd2))
'''
        self.assertEqual(found(body), [("mc_m(c.sf, c.nd1) - mc_m(c.kf, c.nd2)", "one")])
        sub, _, _ = c32.seam_names([("s.mojo", SEAMS), ("t.mojo", body + "\n# pk_s as given\n")])
        self.assertEqual(sorted(sub), ["pk_s", "px_s"])

    def test_one_pass_variance(self):
        body = '''
def var1(x: FP, n: Int) -> Float32:
    var s = Float32(0)
    var ss = Float32(0)
    for i in range(n):
        s += x[i]
        ss += x[i] * x[i]
    return ss - s * s / Float32(n)
'''
        self.assertEqual([r for _, r in found(body)], ["running"])

    def test_plain_differences_pass(self):
        body = '''
def f(a: Float32, b: Float32, n: Int) -> Float32:
    var e = Float32(0.25)
    for _ in range(3):
        e = e - Float32(0.0625) * (Float32(0.125) * e)
    var k = 0
    var t = 0
    for i in range(n):
        k += i * 2
        t += i * 3
    return pk_s(a, b) + Float32(k - t) + e
'''
        self.assertEqual(found(body), [])

    def test_tree_passes(self):
        lines = []
        self.assertEqual(c32.audit(ROOT, None, out=lines.append), 0, lines[-5:])


if __name__ == "__main__":
    unittest.main()
