"""Test automatici: python -m unittest discover tests"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import Pipeline, Registry  # noqa: E402
from core.imageio import build_report, load_image, save_image  # noqa: E402


def sample(h=64, w=80, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((h, w, 3), dtype=np.float32)


class TestFilters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = Registry([ROOT / "filters", ROOT / "plugins"])
        cls.reg.load()

    def test_no_load_errors(self):
        self.assertEqual(self.reg.errors, [])
        self.assertGreater(len(self.reg.filters), 20)

    def test_every_filter_defaults_and_extremes(self):
        img = sample()
        for fid, f in self.reg.filters.items():
            variants = [f.defaults()]
            for p in f.params:
                if p.kind in ("int", "float"):
                    variants += [{**f.defaults(), p.name: p.min}, {**f.defaults(), p.name: p.max}]
                elif p.kind == "choice":
                    variants += [{**f.defaults(), p.name: c} for c in p.choices]
                elif p.kind == "bool":
                    variants.append({**f.defaults(), p.name: not p.default})
            for params in variants:
                with self.subTest(filter=fid, params=params):
                    try:
                        out = f.run(img, params)
                    except ValueError:
                        # ammesso solo per configurazioni geometriche degeneri
                        self.assertEqual(fid, "perspective")
                        continue
                    self.assertEqual(out.dtype, np.float32)
                    self.assertEqual(out.ndim, 3)
                    self.assertEqual(out.shape[2], 3)
                    self.assertTrue(np.isfinite(out).all())
                    self.assertGreaterEqual(out.min(), 0.0)
                    self.assertLessEqual(out.max(), 1.0)

    def test_identity_defaults(self):
        img = sample()
        for fid in ("brightness_contrast", "gamma", "levels"):
            out = self.reg.get(fid).run(img, {})
            np.testing.assert_allclose(out, img, atol=1e-5, err_msg=fid)

    def test_translate_integer_shift(self):
        img = sample()
        out = self.reg.get("translate").run(img, {"dx": 5, "dy": 3,
                                                   "interp": "Nearest (nessuna interpolazione)"})
        np.testing.assert_allclose(out[3:, 5:], img[:-3, :-5])

    def test_wiener_restores_motion_blur(self):
        import cv2
        img = np.zeros((96, 96, 3), np.float32)
        img[30:66, 40:56] = 1.0
        psf = np.zeros((11, 11), np.float32); psf[5, :] = 1 / 11
        blurred = cv2.filter2D(img, -1, psf, borderType=cv2.BORDER_REFLECT)
        restored = self.reg.get("motion_deblur").run(blurred, {"length": 10, "angle": 0, "snr": 1000})
        self.assertLess(np.abs(restored - img).mean(), np.abs(blurred - img).mean())


    def test_perspective_rectifies_quad(self):
        import cv2
        # rettangolo bianco 200x100 deformato in prospettiva: deve tornare rettangolo
        img = np.zeros((300, 400, 3), np.float32)
        quad = np.float32([[100, 80], [300, 60], [320, 240], [90, 220]])
        rect = np.float32([[0, 0], [199, 0], [199, 99], [0, 99]])
        M = cv2.getPerspectiveTransform(rect, quad)
        cv2.warpPerspective(np.ones((100, 200, 3), np.float32), M, (400, 300), dst=img,
                            borderMode=cv2.BORDER_TRANSPARENT)
        params = {}
        for k, (x, y) in enumerate(quad, 1):
            params[f"x{k}"], params[f"y{k}"] = x / 400 * 100, y / 300 * 100
        out = self.reg.get("perspective").run(img, {**params, "aspect": "Misure reali",
                                                    "real_w": 2, "real_h": 1})
        self.assertAlmostEqual(out.shape[1] / out.shape[0], 2.0, delta=0.05)
        self.assertGreater(out[3:-3, 3:-3].mean(), 0.97)     # tutto dentro il rettangolo
        whole = self.reg.get("perspective").run(img, {**params, "output": "Immagine intera"})
        self.assertGreater(whole.shape[0] * whole.shape[1], out.shape[0] * out.shape[1])

    def test_gray_levels(self):
        f = self.reg.get("extract_channel")
        img = sample()
        full = f.run(img, {"channel": "Media RGB"})                 # default 256 = nessuna riduzione
        np.testing.assert_allclose(full[..., 0], img.mean(axis=2), atol=1e-6)
        for n in (2, 3, 16, 255):
            out = f.run(img, {"channel": "Media RGB", "levels": n})
            vals = np.unique(out[..., 0])
            self.assertLessEqual(len(vals), n)
            np.testing.assert_allclose(vals * (n - 1), np.round(vals * (n - 1)), atol=1e-5)
            self.assertLessEqual(np.abs(out[..., 0] - full[..., 0]).max(), 0.5 / (n - 1) + 1e-6)
        bw = f.run(img, {"channel": "Media RGB", "levels": 2})
        self.assertEqual(set(np.unique(bw).tolist()), {0.0, 1.0})
        self.assertEqual(f.normalize_params({"channel": "Rosso"})["levels"], 256)  # vecchi progetti


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.reg = Registry([ROOT / "filters", ROOT / "plugins"])
        self.reg.load()

    def test_roundtrip_and_reproducibility(self):
        p = Pipeline(self.reg)
        p.add("clahe", {"clip": 3})
        p.add("unsharp_mask")
        p.add("rotate", {"angle": 12.5})
        img = sample()
        a = p.process(img)
        p2 = Pipeline(self.reg)
        p2.load_dict(json.loads(json.dumps(p.to_dict())))
        np.testing.assert_array_equal(a, p2.process(img))

    def test_cache_and_disable(self):
        p = Pipeline(self.reg)
        p.add("invert")
        img = sample()
        np.testing.assert_allclose(p.process(img), 1 - img, atol=1e-6)
        p.steps[0].enabled = False
        np.testing.assert_array_equal(p.process(img), img)

    def test_region_limits_effect(self):
        p = Pipeline(self.reg)
        p.add("invert")
        p.steps[0].region = {"shape": "rect", "points": [[0.25, 0.25], [0.5, 0.5]],
                             "feather": 0, "invert": False}
        img = sample(100, 100)
        out = p.process(img)
        np.testing.assert_allclose(out[30:45, 30:45], 1 - img[30:45, 30:45], atol=1e-6)
        np.testing.assert_array_equal(out[60:, 60:], img[60:, 60:])        # fuori: invariato
        p.steps[0].region["invert"] = True
        out = p.process(img)
        np.testing.assert_array_equal(out[30:45, 30:45], img[30:45, 30:45])
        np.testing.assert_allclose(out[60:, 60:], 1 - img[60:, 60:], atol=1e-6)
        for shape, pts in (("ellipse", [[0.1, 0.1], [0.9, 0.6]]),
                           ("polygon", [[0.1, 0.1], [0.9, 0.2], [0.5, 0.9]])):
            p.steps[0].region = {"shape": shape, "points": pts, "feather": 5, "invert": False}
            out = p.process(img)
            self.assertTrue(np.isfinite(out).all())
            self.assertFalse(np.array_equal(out, img))
        # salvataggio e ricarica mantengono l'area
        p2 = Pipeline(self.reg)
        p2.load_dict(json.loads(json.dumps(p.to_dict())))
        np.testing.assert_array_equal(p2.process(img), out)

    def test_region_rejects_geometry_change(self):
        p = Pipeline(self.reg)
        p.add("resize")
        p.steps[0].region = {"shape": "rect", "points": [[0.2, 0.2], [0.6, 0.6]]}
        img = sample()
        np.testing.assert_array_equal(p.process(img), img)     # passo saltato…
        self.assertIn("intera immagine", p.last_results[0].error)    # …con errore esplicito

    def test_categories_numbered_and_ordered(self):
        cats = list(self.reg.by_category())
        nums = [int(c.split(".")[0]) for c in cats]
        self.assertEqual(nums, sorted(nums))                  # «10. …» dopo «9. …»
        self.assertEqual(len(nums), len(set(nums)))           # nessun numero ripetuto
        from core.registry import _category_key
        self.assertEqual(sorted(["Altro", "10. B", "2. A"], key=_category_key), ["2. A", "10. B", "Altro"])

    def test_whole_image_filters(self):
        geo = {"translate", "rotate", "flip", "resize", "crop", "perspective"}
        flagged = {fid for fid, f in self.reg.filters.items() if f.whole_image}
        # deinterlacciamento e riduzione dei blocchi dipendono dalla posizione delle righe
        # (parità, griglia dei blocchi): su un ritaglio cambierebbe
        self.assertEqual(flagged, geo | {"deinterlace", "deblock"})
        # un progetto vecchio con un'area su un filtro geometrico: area ignorata con avviso
        p = Pipeline(self.reg)
        w = p.load_dict({"steps": [{"filter": "crop", "params": {"left": 10},
                                    "region": {"shape": "rect", "points": [[0.1, 0.1], [0.5, 0.5]]}},
                                   {"filter": "gamma", "params": {"gamma": 2.0},
                                    "region": {"shape": "rect", "points": [[0.1, 0.1], [0.5, 0.5]]}}]})
        self.assertIsNone(p.steps[0].region)
        self.assertIsNotNone(p.steps[1].region)             # gli altri filtri mantengono l'area
        self.assertTrue(any("intera immagine" in x for x in w))
        img = sample(64, 80)
        out = p.process(img)
        self.assertEqual(out.shape[1], 80 - int(80 * 0.10))   # ritaglio applicato davvero
        self.assertTrue(all(r.error is None for r in p.last_results))

    def test_flip_resize_crop_do_what_they_say(self):
        img = sample(40, 60)
        flip = self.reg.get("flip").run(img, {"axis": "Orizzontale"})
        np.testing.assert_array_equal(flip, img[:, ::-1])
        self.assertEqual(self.reg.get("resize").run(img, {"scale": 2.0}).shape[:2], (80, 120))
        self.assertEqual(self.reg.get("resize").run(img, {"scale": 0.5}).shape[:2], (20, 30))
        crop = self.reg.get("crop").run(img, {"left": 50, "top": 25})
        np.testing.assert_array_equal(crop, img[10:, 30:])

    def test_missing_filter_is_kept(self):
        p = Pipeline(self.reg)
        warn = p.load_dict({"steps": [{"filter": "non_esiste", "params": {}}]})
        self.assertTrue(warn)
        p.process(sample())
        self.assertIsNotNone(p.last_results[0].error)

    def test_broken_plugin_does_not_crash(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "rotto.py").write_text("raise RuntimeError('boom')")
            Path(d, "dup.py").write_text(
                "from core import Filter\nclass X(Filter):\n    id='invert'\n    name='finto'\n"
                "    def apply(self, img): return img\n")
            reg = Registry([ROOT / "filters", Path(d)])
            reg.load()
            self.assertEqual(len(reg.errors), 2)
            self.assertEqual(reg.get("invert").name, "Negativo")   # built-in non sovrascritto

    def test_io_unicode_path_and_report(self):
        img = sample()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "prova_città.png")
            save_image(img, path)
            back, info = load_image(path)
            self.assertEqual(back.shape, img.shape)
            self.assertLess(np.abs(back - img).max(), 1 / 255 + 1e-6)
            p = Pipeline(self.reg)
            p.add("ela")
            html = build_report(info, back, p.process(back), p, self.reg, "Test", "nota")
            self.assertIn(info["sha256"], html)
            self.assertIn("Error Level Analysis", html)


if __name__ == "__main__":
    unittest.main()
