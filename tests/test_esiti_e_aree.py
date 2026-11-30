"""Esito reale dei passi nel report e statistiche calcolate solo sull'area scelta."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import Filter, Pipeline, Registry  # noqa: E402
from core.imageio import build_report, load_image, save_image  # noqa: E402


class Guasto(Filter):
    id = "guasto"
    name = "Filtro guasto"
    source = "guasto.py"

    def apply(self, img):
        raise RuntimeError("boom <test>")


def registry():
    reg = Registry([ROOT / "filters", ROOT / "plugins"])
    reg.load()
    reg.filters["guasto"] = Guasto()
    return reg


class TestEsitiNelReport(unittest.TestCase):
    def setUp(self):
        self.reg = registry()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        path = Path(self._tmp.name, "a.png")
        save_image(np.random.default_rng(0).random((32, 40, 3), dtype=np.float32), path)
        self.img, self.info = load_image(path)
        self.pipe = Pipeline(self.reg)

    def report(self, **kw):
        out = self.pipe.process(self.img)
        return build_report(self.info, self.img, out, self.pipe, self.reg, **kw)

    def test_success_and_disabled(self):
        self.pipe.add("invert")
        self.pipe.add("gamma")
        self.pipe.steps[1].enabled = False
        html = self.report()
        self.assertEqual(html.count("<td>applicato</td>"), 1)
        self.assertIn("disabilitato", html)
        self.assertNotIn("NON APPLICATO", html)

    def test_failed_step(self):
        self.pipe.add("invert")
        self.pipe.add("guasto")
        html = self.report()
        self.assertEqual(html.count("<td>applicato</td>"), 1)
        self.assertIn("NON APPLICATO", html)
        self.assertIn("boom &lt;test&gt;", html)
        self.assertIn("1 passo su 2", html)

    def test_failed_step_from_cache(self):
        """L'interfaccia ha già elaborato: il report rilegge i passi dalla cache."""
        self.pipe.add("guasto")
        self.pipe.process(self.img)
        self.pipe.process(self.img)
        self.assertIn("boom", self.pipe.last_results[0].error)
        self.assertIn("NON APPLICATO", self.report())

    def test_missing_filter(self):
        self.pipe.load_dict({"steps": [{"filter": "non_esiste", "params": {}}]})
        html = self.report()
        self.assertNotIn("<td>applicato</td>", html)
        self.assertIn("NON APPLICATO", html)

    def test_geometry_on_area_is_not_applied(self):
        self.pipe.add("resize")
        self.pipe.steps[0].region = {"shape": "rect", "points": [[0.2, 0.2], [0.6, 0.6]]}
        self.assertIn("NON APPLICATO", self.report())

    def test_outcome_unknown_is_never_reported_as_applied(self):
        self.pipe.add("gamma")
        html = build_report(self.info, self.img, self.img, self.pipe, self.reg)      # mai elaborato
        self.assertNotIn("<td>applicato</td>", html)
        self.assertIn("esito non disponibile", html)
        self.pipe.process(self.img)
        self.pipe.steps[0].params["gamma"] = 2.0             # modificato dopo l'elaborazione
        html = build_report(self.info, self.img, self.img, self.pipe, self.reg)
        self.assertNotIn("<td>applicato</td>", html)

    def test_results_are_those_of_that_run(self):
        """Un'elaborazione successiva (es. anteprima in un altro thread) non cambia gli esiti."""
        self.pipe.add("guasto")
        out, results = self.pipe.process_with_results(self.img)
        self.pipe.process(self.img, [])
        html = build_report(self.info, self.img, out, self.pipe, self.reg, results=results)
        self.assertIn("NON APPLICATO", html)


class TestStatisticheSullArea(unittest.TestCase):
    H, W = 120, 140

    def setUp(self):
        self.reg = registry()
        ramp = np.linspace(0.4, 0.6, 40, dtype=np.float32)
        self.patch = np.dstack([np.tile(ramp, (40, 1)), np.tile(ramp[:, None] * 0.8, (1, 40)),
                                np.tile(ramp[::-1], (40, 1))])

    def run_on(self, fid, params, border, region):
        img = np.full((self.H, self.W, 3), border, np.float32)
        img[40:80, 50:90] = self.patch
        pipe = Pipeline(self.reg)
        pipe.add(fid, params).region = region
        out = pipe.process(img)
        self.assertIsNone(pipe.last_results[0].error)
        return img, out

    def region(self, shape="rect", **kw):
        pts = {"rect": [(50, 40), (89, 79)], "ellipse": [(53, 43), (86, 76)],
               "polygon": [(52, 42), (87, 45), (70, 77)]}[shape]
        return {"shape": shape, "points": [[x / (self.W - 1), y / (self.H - 1)] for x, y in pts],
                "feather": 0, "invert": False, **kw}

    CASES = [("auto_stretch", {}), ("auto_stretch", {"per_channel": True}),
             ("hist_equalize", {}), ("color_balance", {"gray_world": True})]

    def test_surroundings_do_not_matter(self):
        for shape in ("rect", "ellipse", "polygon"):
            for fid, params in self.CASES:
                with self.subTest(fid=fid, params=params, shape=shape):
                    ref = None
                    for border in (0.0, 0.5, 1.0):
                        img, out = self.run_on(fid, params, border, self.region(shape))
                        np.testing.assert_array_equal(out[:30], img[:30])
                        core = out[50:56, 66:74]             # interno a tutte le forme
                        ref = core if ref is None else ref
                        np.testing.assert_allclose(core, ref, atol=1e-5)

    def test_sobel_surroundings_do_not_matter(self):
        """Il gradiente sul bordo legge i pixel esterni, ma non deve cambiare la normalizzazione."""
        for shape in ("rect", "ellipse", "polygon"):
            for ksize in (1, 3, 5, 7):
                with self.subTest(shape=shape, ksize=ksize):
                    ref = None
                    for border in (0.0, 0.5, 1.0):
                        _, out = self.run_on("sobel", {"ksize": ksize}, border, self.region(shape))
                        core = out[50:56, 66:74]
                        ref = core if ref is None else ref
                        np.testing.assert_allclose(core, ref, atol=1e-5)
                    self.assertGreater(ref.max(), 0)

    def test_sobel_image_sides_count(self):
        """Un'area che copre tutta l'immagine dà lo stesso risultato di nessuna area."""
        img = np.zeros((40, 50, 3), np.float32)
        img[20:] = np.linspace(1.0, 0.0, 50, dtype=np.float32)[None, :, None]   # massimo sul lato sinistro
        p = Pipeline(self.reg)
        p.add("sobel").region = {"shape": "rect", "points": [[0, 0], [1, 1]], "feather": 0, "invert": False}
        np.testing.assert_allclose(p.process(img), self.reg.get("sobel").run(img, {}), atol=1e-6)

    def test_clahe_rectangle(self):
        a = self.run_on("clahe", {}, 0.0, self.region())[1][40:80, 50:90]
        b = self.run_on("clahe", {}, 1.0, self.region())[1][40:80, 50:90]
        np.testing.assert_allclose(a, b, atol=1e-5)

    def test_same_as_cropping(self):
        for fid, params in self.CASES + [("clahe", {})]:
            with self.subTest(fid=fid, params=params):
                _, out = self.run_on(fid, params, 1.0, self.region())
                alone = self.reg.get(fid).run(self.patch, params)
                np.testing.assert_allclose(out[40:80, 50:90], alone, atol=1e-5)

    def test_inverted_area_ignores_the_inside(self):
        img = np.random.default_rng(1).random((80, 80, 3), dtype=np.float32)
        img2 = img.copy()
        img2[20:60, 20:60] = 1.0
        reg = {"shape": "rect", "points": [[20 / 79, 20 / 79], [59 / 79, 59 / 79]],
               "feather": 0, "invert": True}
        outs = []
        for im in (img, img2):
            p = Pipeline(self.reg)
            p.add("auto_stretch", {"low": 5, "high": 95}).region = reg
            outs.append(p.process(im))
        np.testing.assert_allclose(outs[0][:20], outs[1][:20], atol=1e-5)

    def test_feather_and_tiny_areas(self):
        for fid, params in self.CASES + [("clahe", {}), ("sobel", {"ksize": 7})]:
            for pts in ([(60, 50), (60, 50)], [(0, 0), (2, 1)], [(50, 40), (89, 79)]):
                for feather in (0, 10):
                    with self.subTest(fid=fid, pts=pts, feather=feather):
                        reg = self.region(feather=feather)
                        reg["points"] = [[x / (self.W - 1), y / (self.H - 1)] for x, y in pts]
                        self.assertTrue(np.isfinite(self.run_on(fid, params, 0.2, reg)[1]).all())

    def test_neighbourhood_filters_keep_context(self):
        """I filtri di vicinato devono ancora vedere i pixel intorno all'area."""
        img = np.random.default_rng(2).random((self.H, self.W, 3), dtype=np.float32)
        for fid, params in (("gaussian_blur", {}), ("unsharp_mask", {"radius": 2})):
            if self.reg.get(fid) is None:
                continue
            p = Pipeline(self.reg)
            p.add(fid, params).region = self.region()
            whole = self.reg.get(fid).run(img, params)
            np.testing.assert_allclose(p.process(img)[40:80, 50:90], whole[40:80, 50:90], atol=2e-3)

    def test_whole_image_result_unchanged(self):
        img = np.random.default_rng(3).random((50, 60, 3), dtype=np.float32)
        out = self.reg.get("auto_stretch").run(img, {"per_channel": True})
        exp = np.empty_like(img)
        for c in range(3):
            lo, hi = np.percentile(img[..., c], [0.5, 99.5])
            exp[..., c] = (img[..., c] - lo) / (hi - lo)
        np.testing.assert_allclose(out, np.clip(exp, 0, 1), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
