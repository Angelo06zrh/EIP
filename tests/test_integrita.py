"""Integrità dell'originale: verifica dell'hash nel report e divieto di sovrascrittura."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import Pipeline, Registry, stego  # noqa: E402
from core.imageio import (OverwriteOriginalError, build_report, check_not_original,  # noqa: E402
                          load_image, save_image, sha256_file, verify_original)


class TestIntegrita(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = Registry([ROOT / "filters", ROOT / "plugins"])
        cls.reg.load()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="eip_città_"))      # anche con caratteri accentati
        self.orig = self.tmp / "reperto.png"
        shutil.copy(ROOT / "esempi" / "targa_mossa.png", self.orig)
        self.img, self.info = load_image(self.orig)
        self.pipe = Pipeline(self.reg)
        self.pipe.add("gamma", {"gamma": 1.4})
        self.res = self.pipe.process(self.img)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def report(self):
        return build_report(self.info, self.img, self.res, self.pipe, self.reg)

    def test_unchanged_file_is_verified(self):
        before = sha256_file(self.orig)
        self.assertEqual(verify_original(self.info)["status"], "ok")
        html = self.report()
        self.assertIn("Integrità verificata", html)
        self.assertNotIn("ATTENZIONE", html)
        self.assertEqual(sha256_file(self.orig), before)          # il report non tocca il file

    def test_modified_file_is_reported(self):
        data = bytearray(self.orig.read_bytes())
        data[-20] ^= 0xFF                                         # un solo byte cambiato
        self.orig.write_bytes(bytes(data))
        ver = verify_original(self.info)
        self.assertEqual(ver["status"], "modified")
        self.assertNotEqual(ver["sha256_now"], self.info["sha256"])
        html = self.report()
        self.assertIn("è cambiato dopo", html)
        self.assertIn(ver["sha256_now"], html)
        self.assertNotIn("Integrità verificata", html)

    def test_missing_file_is_reported(self):
        self.orig.unlink()
        self.assertEqual(verify_original(self.info)["status"], "missing")
        self.assertIn("non è più presente", self.report())

    def test_save_over_original_is_refused(self):
        before = sha256_file(self.orig)
        same_file_other_spelling = self.tmp / "." / "REPERTO.PNG" if sys.platform == "win32" else self.orig
        for target in (self.orig, same_file_other_spelling):
            with self.assertRaises(OverwriteOriginalError):
                save_image(self.res, target, protect=(self.info["path"],))
        with self.assertRaises(OverwriteOriginalError):
            stego.save_uint8(stego.load_uint8(self.orig)[0], self.orig, protect=(str(self.orig),))
        self.assertEqual(sha256_file(self.orig), before)
        # un altro nome nella stessa cartella va bene
        save_image(self.res, self.tmp / "elaborata.png", protect=(self.info["path"],))
        self.assertTrue((self.tmp / "elaborata.png").exists())
        check_not_original(self.tmp / "nuovo.png", self.orig, None)  # nessuna eccezione

    def test_cli_refuses_output_equal_to_input(self):
        proj = self.tmp / "p.eip.json"
        proj.write_text('{"format": 1, "steps": [{"filter": "gamma", "params": {"gamma": 1.4}}]}',
                        encoding="utf-8")
        before = sha256_file(self.orig)
        r = subprocess.run([sys.executable, str(ROOT / "main.py"), "--apply", str(proj),
                            "-i", str(self.orig), "-o", str(self.orig)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("non può essere sovrascritto", r.stderr)
        self.assertEqual(sha256_file(self.orig), before)


if __name__ == "__main__":
    unittest.main()
