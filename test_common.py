"""Offline tests for the run-home login links (no model calls)."""
import os
import tempfile
import unittest
from pathlib import Path

from common import link_auth


class LinkAuthTest(unittest.TestCase):
    def test_links_token_and_lock_and_repairs_old_homes(self):
        with tempfile.TemporaryDirectory() as d:
            src, home = Path(d) / "src", Path(d) / "run" / "home"
            src.mkdir()
            home.mkdir(parents=True)
            (src / "auth.json").write_text("{}")
            (home / "auth.json").symlink_to(src / "auth.json")  # a pre-fix home: token linked, own lock file
            (home / "auth.lock").write_text("")
            link_auth(home, src)
            for name in ("auth.json", "auth.lock"):
                self.assertTrue((home / name).is_symlink(), name)
                self.assertEqual(Path(os.readlink(home / name)), src / name)
            self.assertTrue((src / "auth.lock").exists())
            link_auth(home, src)  # idempotent
            self.assertEqual(Path(os.readlink(home / "auth.lock")), src / "auth.lock")

    def test_source_home_is_left_alone(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d)
            (src / "auth.json").write_text("{}")
            link_auth(src, src)
            self.assertFalse((src / "auth.json").is_symlink())


if __name__ == "__main__":
    unittest.main()
