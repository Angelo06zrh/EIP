"""Filtri nel dominio della frequenza (plug-in spettro_fft)."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import Registry  # noqa: E402

H, W = 128, 160
FX = 24                      # periodi orizzontali del disturbo nell'immagine


def scene():
    """Gradiente morbido (contenuto 'vero') + righe verticali periodiche (disturbo)."""
    yy, xx = np.mgrid[:H, :W]
    base = 0.3 + 0.4 * xx / W + 0.1 * np.sin(yy / 20.0)
    noise = 0.15 * np.sin(2 * np.pi * FX * xx / W)
    img = np.repeat((base + noise)[..., None], 3, axis=2).astype(np.float32)
    return img, np.repeat(base[..., None], 3, axis=2).astype(np.float32)


def periodic_amplitude(img):
    """Ampiezza della componente a frequenza FX (dallo spettro)."""
    F = np.fft.fft2(img[..., 0])
    return np.abs(F[0, FX]) / (H * W / 2)


class TestFrequenza(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = Registry([ROOT / "filters", ROOT / "plugins"])
        cls.reg.load()

    def test_spectrum_shows_peak_and_phase(self):
        img, _ = scene()
        f = self.reg.get("fft_spectrum")
        mag = f.run(img, {})[..., 0]
        self.assertEqual(mag.shape, (H, W))
        cy, cx = H // 2, W // 2
        # i due picchi del disturbo, simmetrici rispetto al centro
        self.assertGreater(mag[cy, cx + FX], 0.6)
        self.assertGreater(mag[cy, cx - FX], 0.6)
        self.assertLess(mag[cy + 20, cx + FX], 0.3)
        phase = f.run(img, {"show": "Fase"})
        self.assertTrue(0.0 <= phase.min() and phase.max() <= 1.0)
        self.assertEqual(f.run(img, {"window": True}).shape, img.shape)

    def test_low_pass_removes_stripes_high_pass_keeps_them(self):
        img, base = scene()
        f = self.reg.get("freq_filter")
        a0 = periodic_amplitude(img)
        lp = f.run(img, {"kind": "Passa-basso", "profile": "Gaussiano", "cutoff": 10})
        self.assertLess(periodic_amplitude(lp), 0.1 * a0)
        self.assertLess(np.abs(lp - base)[20:-20, 20:-20].mean(), 0.03)   # il contenuto resta
        hp = f.run(img, {"kind": "Passa-alto", "profile": "Gaussiano", "cutoff": 10})
        self.assertGreater(periodic_amplitude(hp), 0.8 * a0)
        self.assertAlmostEqual(float(hp.mean()), 0.5, delta=0.03)          # grigio medio

    def test_profiles_and_band(self):
        img, _ = scene()
        f = self.reg.get("freq_filter")
        for profile in ("Ideale", "Gaussiano", "Butterworth"):
            out = f.run(img, {"kind": "Passa-basso", "profile": profile, "cutoff": 10})
            self.assertEqual(out.shape, img.shape)
        # banda di larghezza zero: elimina-banda non toglie nulla
        same = f.run(img, {"kind": "Elimina-banda", "profile": "Ideale", "cutoff": 30, "cutoff2": 30})
        np.testing.assert_allclose(same, np.clip(img, 0, 1), atol=1e-4)
        H_ = f.run(img, {"kind": "Passa-basso", "profile": "Ideale", "cutoff": 20,
                         "view": "Funzione di trasferimento"})[..., 0]
        self.assertEqual(H_[H // 2, W // 2], 1.0)
        self.assertEqual(H_[0, 0], 0.0)

    def test_manual_notch(self):
        img, base = scene()
        f = self.reg.get("notch_manual")
        np.testing.assert_array_equal(f.run(img, {}), img)            # nessun punto = invariata
        x = (W // 2 + FX) / W * 100                                   # clic sul picco di destra
        y = (H // 2) / H * 100
        out = f.run(img, {"count": 1, "x1": x, "y1": y, "radius": 2})
        self.assertLess(periodic_amplitude(out), 0.05 * periodic_amplitude(img))
        self.assertLess(np.abs(out - base).mean(), 0.02)
        spec = f.run(img, {"count": 1, "x1": x, "y1": y, "radius": 2, "view": "Spettro con i notch"})
        self.assertLess(spec[H // 2, W // 2 + FX, 0], 0.05)                # buco sul picco…
        self.assertLess(spec[H // 2, W // 2 - FX, 0], 0.05)                # …e sul simmetrico

    def test_auto_notch_still_works(self):
        img, base = scene()
        out = self.reg.get("notch_periodic").run(img, {"peaks": 1})
        self.assertLess(periodic_amplitude(out), 0.1 * periodic_amplitude(img))


if __name__ == "__main__":
    unittest.main()
