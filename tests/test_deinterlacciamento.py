"""Test del plug-in di deinterlacciamento: python -m unittest tests.test_deinterlacciamento"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import Pipeline, Registry  # noqa: E402

INTERP, ADAPTIVE, BLEND, EXTRACT = ("Interpolazione", "Adattivo (solo dove c'è il pettine)",
                                    "Fusione dei semiquadri", "Estrai il semiquadro (metà altezza)")
EVEN, ODD = "Pari (righe 0, 2, 4…)", "Dispari (righe 1, 3, 5…)"
BRIGHT = 0.9


def interlaced(h=48, w=64):
    """Sfondo fermo (sfumatura orizzontale, uguale su tutte le righe) e un quadrato
    in movimento: il semiquadro pari lo vede a x 10-19, quello dispari a x 30-39."""
    bg = 0.2 + 0.4 * np.arange(w, dtype=np.float32) / (w - 1)
    img = np.repeat(np.tile(bg, (h, 1))[:, :, None], 3, axis=2)
    img[16:32:2, 10:20] = BRIGHT
    img[17:32:2, 30:40] = BRIGHT
    return np.ascontiguousarray(img)


class TestDeinterlace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = Registry([ROOT / "filters", ROOT / "plugins"])
        cls.reg.load()
        cls.f = cls.reg.get("deinterlace")

    def run_f(self, img, **params):
        return self.f.run(img, params)

    def test_loaded_and_whole_image(self):
        self.assertEqual(self.reg.errors, [])
        self.assertIsNotNone(self.f)
        self.assertTrue(self.f.whole_image)

    def test_interpolation_keeps_one_field(self):
        img = interlaced()
        out = self.run_f(img, method=INTERP, field=EVEN)
        np.testing.assert_array_equal(out[0::2], img[0::2])          # righe pari intatte
        np.testing.assert_allclose(out[1:47:2], (img[0:46:2] + img[2:48:2]) * 0.5, atol=1e-6)
        np.testing.assert_array_equal(out[47], img[46])              # ultima riga: solo quella sopra
        # il quadrato del semiquadro pari è pieno, quello del dispari è sparito
        np.testing.assert_allclose(out[16:31, 10:20], BRIGHT, atol=1e-6)
        np.testing.assert_allclose(out[:, 30:40], np.repeat(img[0:1, 30:40], 48, axis=0), atol=1e-6)

    def test_odd_field(self):
        img = interlaced()
        out = self.run_f(img, method=INTERP, field=ODD)
        np.testing.assert_array_equal(out[1::2], img[1::2])
        np.testing.assert_array_equal(out[0], img[1])                # prima riga: solo quella sotto
        np.testing.assert_allclose(out[17:32, 30:40], BRIGHT, atol=1e-6)
        self.assertLess(out[16:32, 10:20].max(), BRIGHT - 0.1)

    def test_adaptive_touches_only_the_comb(self):
        img = interlaced()
        out = self.run_f(img, method=ADAPTIVE, field=EVEN)
        interp = self.run_f(img, method=INTERP, field=EVEN)
        # zone ferme: pixel originali, bit per bit
        np.testing.assert_array_equal(out[:15], img[:15])
        np.testing.assert_array_equal(out[33:], img[33:])
        np.testing.assert_array_equal(out[:, 45:], img[:, 45:])
        # pettine: corretto come con l'interpolazione
        np.testing.assert_allclose(out[17:31:2, 30:40], interp[17:31:2, 30:40], atol=1e-6)
        np.testing.assert_allclose(out[17:31:2, 10:20], BRIGHT, atol=1e-6)

    def test_adaptive_ignores_normal_edges(self):
        # bordo orizzontale netto e sfumatura verticale: non sono pettine
        img = np.zeros((40, 30, 3), np.float32)
        img[20:] = 1.0
        img[:, 15:] = np.linspace(0, 1, 40, dtype=np.float32)[:, None, None]
        out = self.run_f(img, method=ADAPTIVE, field=EVEN)
        np.testing.assert_array_equal(out, img)

    def test_mask_view(self):
        img = interlaced()
        out = self.run_f(img, method=ADAPTIVE, field=EVEN, show_mask=True)
        self.assertGreater(out[17, 35, 0], out[17, 35, 1] + 0.5)     # pettine segnato in rosso
        self.assertAlmostEqual(float(out[5, 50, 0]), float(out[5, 50, 1]), places=6)   # resto grigio

    def test_blend(self):
        img = interlaced()
        out = self.run_f(img, method=BLEND, field=ODD)
        np.testing.assert_allclose(out[1:-1], (img[:-2] + 2 * img[1:-1] + img[2:]) / 4, atol=1e-6)
        np.testing.assert_allclose(out[0], (3 * img[0] + img[1]) / 4, atol=1e-6)

    def test_extract_field(self):
        img = interlaced()
        np.testing.assert_array_equal(self.run_f(img, method=EXTRACT, field=EVEN), img[0::2])
        np.testing.assert_array_equal(self.run_f(img, method=EXTRACT, field=ODD), img[1::2])
        odd_h = interlaced(h=47)
        self.assertEqual(self.run_f(odd_h, method=EXTRACT, field=EVEN).shape[0], 24)
        self.assertEqual(self.run_f(odd_h, method=EXTRACT, field=ODD).shape[0], 23)

    def test_tiny_images(self):
        for h in (1, 2, 3):
            img = np.random.default_rng(h).random((h, 5, 3), dtype=np.float32)
            for method in (INTERP, ADAPTIVE, BLEND, EXTRACT):
                for field in (EVEN, ODD):
                    with self.subTest(h=h, method=method, field=field):
                        out = self.run_f(img, method=method, field=field)
                        self.assertGreaterEqual(out.shape[0], 1)
                        self.assertEqual(out.shape[1:], (5, 3))

    def test_project_area_is_ignored(self):
        p = Pipeline(self.reg)
        warnings = p.load_dict({"steps": [{"filter": "deinterlace", "params": {"method": INTERP},
                                           "region": {"shape": "rect",
                                                      "points": [[0.1, 0.1], [0.5, 0.5]]}}]})
        self.assertIsNone(p.steps[0].region)
        self.assertTrue(any("intera immagine" in w for w in warnings))
        img = interlaced()
        np.testing.assert_array_equal(p.process(img), self.run_f(img, method=INTERP))


if __name__ == "__main__":
    unittest.main()
