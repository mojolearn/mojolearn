"""Wheel inspection must refuse unsafe members without importing package code."""
import tempfile
import unittest
import zipfile
from pathlib import Path

import wheel_api_audit

# The public-surface inventory tests over tools/verify_surface_index.py went with it (deleted; at 838ad63a2e).


class PublicPackageInventoryTests(unittest.TestCase):
    def test_wheel_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            wheel = Path(tmp) / 'invalid.whl'
            with zipfile.ZipFile(wheel, 'w') as archive:
                archive.writestr('mojolearn/../../escape.py', '')
            with self.assertRaisesRegex(ValueError, 'unsafe wheel member'):
                wheel_api_audit.inspect_wheel(wheel)


if __name__ == '__main__':
    unittest.main()
