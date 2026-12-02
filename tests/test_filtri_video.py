"""Test dei plug-in Riduzione dei blocchi e Retinex: python -m unittest tests.test_filtri_video"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import Pipeline, Registry, luminance  # noqa: E402

MANUAL = "Manuale"
FIXED, PERCENT = "Fissa (stabile nei video)", "Percentili (per singola immagine)"
EACH = "Ogni canale (toglie anche le dominanti di colore)"
LUM = "Luminanza (colori fedeli)"
SSR = "Scala singola (SSR)"


def blocky(h=64, w=80, ox=0, oy=0, block=8):
    """Sfumatura liscia resa a blocchi: ogni blocco ha il valore medio (salti di ~0.02
    fra blocchi vicini, come una compressione forte). Griglia che parte da (ox, oy)."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    smooth = 0.2 + 0.3 * x / w + 0.2 * y / h
    bx, by = (x - ox) // block, (y - oy) // block
    img = np.zeros_like(smooth)
    for v in np.unique(by):
        for u in np.unique(bx):
            m = (bx == u) & (by == v)
            img[m] = smooth[m].mean()
    return np.ascontiguousarray(np.repeat(img[:, :, None], 3, axis=2))


def boundary_step(img, ox=0, block=8):
    """Salto medio di luminanza sui confini verticali della griglia."""
    lum = luminance(img)
    cs = np.arange(ox if ox else block, img.shape[1], block)
    return float(np.abs(lum[:, cs] - lum[:, cs - 1]).mean())


class TestDeblock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = Registry([ROOT / "filters", ROOT / "plugins"])
        cls.reg.load()
        cls.f = cls.reg.get("deblock")

    def run_f(self, img, **params):
        return self.f.run(img, params)

    def test_loaded_and_whole_image(self):
        self.assertEqual(self.reg.errors, [])
        self.assertIsNotNone(self.f)
        self.assertTrue(self.f.whole_image)
        self.assertEqual(self.f.category, "8. Video")

    def test_reduces_block_steps(self):
        img = blocky()
        out = self.run_f(img)
        self.assertEqual(out.shape, img.shape)
        self.assertLess(boundary_step(out), boundary_step(img) * 0.6)
        # al centro dei blocchi, lontano dai confini, i pixel restano originali
        rows = np.flatnonzero(np.isin(np.arange(img.shape[0]) % 8, (3, 4)))
        cols = np.flatnonzero(np.isin(np.arange(img.shape[1]) % 8, (3, 4)))
        np.testing.assert_array_equal(out[np.ix_(rows, cols)], img[np.ix_(rows, cols)])

    def test_flat_image_unchanged(self):
        img = np.full((40, 48, 3), 0.4, np.float32)
        np.testing.assert_array_equal(self.run_f(img), img)

    def test_real_edge_kept(self):
        # bordo netto proprio su un confine della griglia: salto oltre la soglia
        img = np.full((32, 48, 3), 0.1, np.float32)
        img[:, 24:] = 0.9
        np.testing.assert_array_equal(self.run_f(img), img)

    def test_textured_side_kept(self):
        # salto piccolo sul confine, ma un lato ha dettagli (righe alternate): non si tocca
        img = np.full((32, 48, 3), 0.5, np.float32)
        img[:, 16:] = 0.53
        img[:, 8:16:2] = 0.7
        out = self.run_f(img)
        np.testing.assert_array_equal(out[:, 12:20], img[:, 12:20])

    def test_textured_side_kept_any_width(self):
        # anche con 1 pixel per lato il controllo «lati piatti» deve valere
        img = np.full((32, 48, 3), 0.5, np.float32)
        img[:, 16:] = 0.53
        img[:, 8:16:2] = 0.7
        for width in (1, 2, 3):
            with self.subTest(width=width):
                out = self.run_f(img, width=width)
                np.testing.assert_array_equal(out[:, 12:20], img[:, 12:20])

    def test_automatic_grid_follows_shift(self):
        img = blocky(ox=3, oy=5)
        auto = self.run_f(img)
        manual = self.run_f(img, grid=MANUAL, offset_x=3, offset_y=5)
        np.testing.assert_array_equal(auto, manual)
        self.assertLess(boundary_step(auto, ox=3), boundary_step(img, ox=3) * 0.6)
        # con la griglia sbagliata i confini veri non vengono corretti
        wrong = self.run_f(img, grid=MANUAL, offset_x=0, offset_y=0)
        self.assertGreater(boundary_step(wrong, ox=3), boundary_step(auto, ox=3) * 1.5)

    def test_real_jpeg(self):
        rng = np.random.default_rng(1)
        y, x = np.mgrid[0:96, 0:128].astype(np.float32)
        src = np.stack([0.3 + 0.4 * x / 128, 0.3 + 0.3 * y / 96, 0.5 + 0.2 * np.sin(x / 20)], 2)
        src = np.clip(src + rng.normal(0, 0.01, src.shape), 0, 1).astype(np.float32)
        ok, buf = cv2.imencode(".jpg", (src * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 10])
        jpg = cv2.imdecode(buf, cv2.IMREAD_COLOR).astype(np.float32) / 255.0
        out = self.run_f(jpg)
        self.assertLess(boundary_step(out), boundary_step(jpg))
        self.assertLessEqual(np.abs(out - src).mean(), np.abs(jpg - src).mean() + 1e-4)

    def test_strength_zero_and_block_sizes(self):
        img = blocky()
        np.testing.assert_allclose(self.run_f(img, strength=0.0), img, atol=1e-7)
        for block in self.f.params[0].choices:
            with self.subTest(block=block):
                self.assertEqual(self.run_f(img, block=block, width=8).shape, img.shape)

    def test_show_corrections(self):
        img = blocky()
        view = self.run_f(img, show=True)
        self.assertGreater(view[10, 8, 0], view[10, 8, 1] + 0.5)      # confine corretto: rosso
        self.assertAlmostEqual(float(view[12, 3, 0]), float(view[12, 3, 1]), places=6)   # interno: grigio

    def test_tiny_images(self):
        for h, w in ((1, 1), (3, 5), (9, 2), (17, 17)):
            img = np.random.default_rng(h * w).random((h, w, 3), dtype=np.float32)
            with self.subTest(h=h, w=w):
                self.assertEqual(self.run_f(img).shape, img.shape)


class TestRetinex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = Registry([ROOT / "filters", ROOT / "plugins"])
        cls.reg.load()
        cls.f = cls.reg.get("retinex")

    def run_f(self, img, **params):
        return self.f.run(img, params)

    @staticmethod
    def scene(h=96, w=128):
        """Texture a scacchi uguale ovunque, illuminata da una luce che va da 3% a 100%."""
        y, x = np.mgrid[0:h, 0:w]
        refl = np.where(((x // 8) + (y // 8)) % 2 == 0, 0.35, 0.75).astype(np.float32)
        refl = np.stack([refl, refl * 0.8, refl * 0.6], 2)
        light = (0.03 + 0.97 * x / (w - 1)).astype(np.float32)
        return np.ascontiguousarray(refl * light[:, :, None])

    @staticmethod
    def detail(img):
        """Contrasto locale nella zona buia: scarto medio dalla media su 16×16 pixel."""
        lum = luminance(img)[:, 8:40]
        return float(np.abs(lum - cv2.blur(lum, (16, 16))).mean())

    def test_loaded(self):
        self.assertEqual(self.reg.errors, [])
        self.assertIsNotNone(self.f)
        self.assertFalse(self.f.whole_image)
        self.assertEqual(self.f.category, "8. Video")

    def test_evens_out_the_light(self):
        img = self.scene()
        for params in ({}, {"norm": PERCENT}, {"channels": EACH}, {"method": SSR}):
            with self.subTest(**params):
                out = self.run_f(img, scale=60.0, **params)
                self.assertEqual(out.shape, img.shape)
                self.assertGreaterEqual(out.min(), 0.0)
                self.assertLessEqual(out.max(), 1.0)
                left, right = luminance(out)[:, 8:40].mean(), luminance(out)[:, -40:-8].mean()
                self.assertGreater(left / right, 0.5)               # in origine circa 0.25
                # i dettagli a sinistra (scacchi) tornano visibili: almeno il doppio del contrasto locale
                self.assertGreater(self.detail(out), 2 * self.detail(img))

    def test_luminance_mode_keeps_hue(self):
        img = self.scene()
        out = self.run_f(img, scale=60.0)
        px = img[40, 100] / img[40, 100].sum()
        po = out[40, 100] / out[40, 100].sum()
        np.testing.assert_allclose(po, px, atol=0.01)

    def test_amount_zero_is_identity(self):
        img = self.scene()
        np.testing.assert_allclose(self.run_f(img, amount=0.0), img, atol=1e-6)

    def test_fixed_norm_ignores_far_pixels(self):
        # con la normalizzazione fissa un dettaglio lontano non cambia il resto
        # dell'immagine (niente sfarfallio nei video); con i percentili sì
        img = self.scene()
        spot = img.copy()
        spot[:6, -6:] = 1.0
        spot[-30:, -30:] = 0.0
        a, b = self.run_f(img, scale=10.0), self.run_f(spot, scale=10.0)
        np.testing.assert_allclose(a[:, :40], b[:, :40], atol=1e-5)
        a, b = self.run_f(img, scale=10.0, norm=PERCENT), self.run_f(spot, scale=10.0, norm=PERCENT)
        self.assertGreater(np.abs(a[:, :40] - b[:, :40]).max(), 1e-3)

    def test_uniform_and_black_images(self):
        for v in (0.0, 0.5, 1.0):
            img = np.full((20, 30, 3), v, np.float32)
            for norm in (FIXED, PERCENT):
                with self.subTest(v=v, norm=norm):
                    out = self.run_f(img, norm=norm)
                    self.assertTrue(np.isfinite(out).all())
                    self.assertLess(float(out.std()), 1e-5)

    def test_large_scale_on_small_image(self):
        img = self.scene(12, 9)
        out = self.run_f(img, scale=500.0)
        self.assertEqual(out.shape, img.shape)
        self.assertTrue(np.isfinite(out).all())

    def test_area_ignores_outside_pixels(self):
        # con un'area, i pixel fuori dal riquadro non devono influire sul risultato dentro
        img = self.scene()
        other = img.copy()
        other[:, :20] = 0.9
        other[:, 90:] = 0.05
        other[:15] = 0.6
        other[70:] = 0.1
        region = {"shape": "rect", "points": [[0.25, 0.25], [0.65, 0.65]], "feather": 0.0}
        for channels in (LUM, EACH):
            for norm in (FIXED, PERCENT):
                with self.subTest(channels=channels, norm=norm):
                    outs = []
                    for src in (img, other):
                        p = Pipeline(self.reg)
                        p.load_dict({"steps": [{"filter": "retinex", "region": region,
                                                 "params": {"scale": 20.0, "channels": channels,
                                                            "norm": norm}}]})
                        outs.append(p.process(src))
                    np.testing.assert_allclose(outs[0][30:60, 40:80], outs[1][30:60, 40:80], atol=1e-6)

    def test_area_and_video_chain(self):
        # Retinex si può limitare a un'area; la riduzione dei blocchi no
        p = Pipeline(self.reg)
        w = p.load_dict({"steps": [
            {"filter": "deblock", "region": {"shape": "rect", "points": [[0.1, 0.1], [0.5, 0.5]]}},
            {"filter": "retinex", "region": {"shape": "rect", "points": [[0.1, 0.1], [0.5, 0.5]]}}]})
        self.assertIsNone(p.steps[0].region)
        self.assertIsNotNone(p.steps[1].region)
        self.assertTrue(any("intera immagine" in x for x in w))
        out = p.process(self.scene())
        self.assertTrue(all(r.error is None for r in p.last_results))
        self.assertEqual(out.shape, self.scene().shape)


if __name__ == "__main__":
    unittest.main()
