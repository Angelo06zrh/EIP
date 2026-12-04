"""Test del tour guidato e delle impostazioni: python -m unittest tests.test_tour"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gui import sistema  # noqa: E402
from gui.impostazioni import load_settings, save_settings  # noqa: E402
from gui.tour import MARGIN, default_steps, place_callout  # noqa: E402


def inside(pos, size, bounds):
    (x, y), (w, h) = pos, size
    return x >= MARGIN and y >= MARGIN and x + w <= bounds[0] - MARGIN and y + h <= bounds[1] - MARGIN


def overlaps(pos, size, rect):
    (x, y), (w, h) = pos, size
    tx, ty, tw, th = rect
    return not (x >= tx + tw or x + w <= tx or y >= ty + th or y + h <= ty)


class TestPlacement(unittest.TestCase):
    BOUNDS, SIZE = (1400, 850), (400, 260)

    def test_no_target_is_centred(self):
        self.assertEqual(place_callout(None, self.SIZE, self.BOUNDS), (500, 295))

    def test_beside_the_target_and_never_on_it(self):
        cases = {"sinistra": (10, 60, 200, 700), "destra": (1000, 40, 390, 230),
                 "in basso": (300, 500, 700, 100), "piccola": (600, 400, 50, 20)}
        for name, rect in cases.items():
            with self.subTest(name):
                pos = place_callout(rect, self.SIZE, self.BOUNDS)
                self.assertTrue(inside(pos, self.SIZE, self.BOUNDS))
                self.assertFalse(overlaps(pos, self.SIZE, rect))

    def test_prefers_the_right_side(self):
        x, y = place_callout((10, 60, 200, 700), self.SIZE, self.BOUNDS)
        self.assertGreaterEqual(x, 210)

    def test_huge_target_gets_box_inside(self):
        rect = (0, 25, 1400, 800)                       # una scheda intera
        pos = place_callout(rect, self.SIZE, self.BOUNDS)
        self.assertTrue(inside(pos, self.SIZE, self.BOUNDS))

    def test_small_window(self):
        for rect in (None, (5, 30, 200, 500), (0, 25, 1000, 560)):
            with self.subTest(rect=rect):
                self.assertTrue(inside(place_callout(rect, self.SIZE, (1000, 600)), self.SIZE, (1000, 600)))


class TestSettings(unittest.TestCase):
    def test_roundtrip_missing_and_corrupt(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sotto" / "impostazioni.json"
            self.assertEqual(load_settings(p), {})                       # file mancante
            self.assertTrue(save_settings(p, {"tour_visto": True}))      # crea anche la cartella
            self.assertEqual(load_settings(p), {"tour_visto": True})
            p.write_text("{non è json", encoding="utf-8")
            self.assertEqual(load_settings(p), {})                       # danneggiato = vuoto
            p.write_text("[1, 2]", encoding="utf-8")
            self.assertEqual(load_settings(p), {})
            self.assertFalse(list(p.parent.glob("*.tmp")))

    def test_unwritable_is_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            blocker = Path(d) / "file"
            blocker.write_text("x", encoding="utf-8")
            self.assertFalse(save_settings(blocker / "impostazioni.json", {"a": 1}))

    def test_config_dir_per_system(self):
        home = Path.home()
        with mock.patch.object(sistema, "IS_WIN", True), mock.patch.object(sistema, "IS_MAC", False), \
                mock.patch.dict(sistema.os.environ, {"APPDATA": str(home / "AD")}):
            self.assertEqual(sistema.config_dir(), home / "AD" / "EIP")
        with mock.patch.object(sistema, "IS_WIN", False), mock.patch.object(sistema, "IS_MAC", True):
            self.assertEqual(sistema.config_dir(), home / "Library" / "Application Support" / "EIP")
        with mock.patch.object(sistema, "IS_WIN", False), mock.patch.object(sistema, "IS_MAC", False), \
                mock.patch.dict(sistema.os.environ, {"XDG_CONFIG_HOME": str(home / "cfg")}):
            self.assertEqual(sistema.config_dir(), home / "cfg" / "EIP")


class TestTourWindow(unittest.TestCase):
    """Il tour sulla finestra vera (saltato se non c'è un display)."""

    @classmethod
    def setUpClass(cls):
        import tkinter as tk
        try:
            from gui.app import App
            cls.app = App(ROOT)
        except tk.TclError as exc:
            raise unittest.SkipTest(f"nessun display: {exc}")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.app.settings_path = Path(cls.tmp.name) / "impostazioni.json"
        cls.app.withdraw()

    @classmethod
    def tearDownClass(cls):
        cls.app.destroy()
        cls.tmp.cleanup()

    def setUp(self):
        self.app.deiconify()
        self.app.update()

    def tearDown(self):
        if self.app._tour is not None:
            self.app._tour.close()
        self.app.withdraw()

    def test_every_step_fits_the_window(self):
        for geometry in ("1400x850", "1000x600"):
            self.app.geometry(geometry)
            self.app.update()
            self.app.start_tour()
            tour = self.app._tour
            bounds = (self.app.winfo_width(), self.app.winfo_height())
            for i, step in enumerate(tour.steps):
                with self.subTest(geometry=geometry, passo=step.title):
                    tour.show(i)
                    self.app.update()
                    x, y, w, h = tour.box_rect()
                    self.assertTrue(inside((x, y), (w, h), bounds), (x, y, w, h, bounds))
                    rect = tour.target_rect()
                    self.assertEqual(rect is None, step.target is None)   # ogni parte è visibile
                    if rect is not None and rect[2] * rect[3] < bounds[0] * bounds[1] / 3:
                        self.assertFalse(overlaps((x, y), (w, h), rect))
            tour.close()

    def test_navigation_and_nothing_else_changes(self):
        app = self.app
        app.sections.select(app.lab)
        before = (app._chain_state(), list(app._undo), app._saved_chain)
        app.start_tour()
        tour = app._tour
        self.assertEqual(tour.index, 0)
        self.assertEqual(app.sections.select(), app.sections.tabs()[0])
        tour.back()
        self.assertEqual(tour.index, 0)
        for _ in range(len(tour.steps) - 1):
            tour.next()
        self.assertEqual(app.sections.select(), str(app.lab))
        tour.next()                                    # «Fine»
        self.assertIsNone(app._tour)
        self.assertEqual(app.sections.select(), str(app.lab))   # scheda di partenza
        self.assertEqual((app._chain_state(), list(app._undo), app._saved_chain), before)
        self.assertEqual([w for w in app.place_slaves()], [])  # nessun resto del tour

    def test_escape_closes(self):
        self.app.start_tour()
        self.app.event_generate("<Escape>")
        self.app.update()
        self.assertIsNone(self.app._tour)

    def test_first_start_only_once(self):
        app = self.app
        app.settings_path.unlink(missing_ok=True)
        app.maybe_first_tour()
        self.assertIsNotNone(app._tour)
        self.assertTrue(json.loads(app.settings_path.read_text(encoding="utf-8"))["tour_visto"])
        app._tour.close()
        app.maybe_first_tour()                         # già visto: non ricompare
        self.assertIsNone(app._tour)

    def test_steps_texts(self):
        self.assertEqual(len(default_steps()), 8)
        for s in default_steps():
            self.assertTrue(s.title and len(s.text) < 600)


if __name__ == "__main__":
    unittest.main()
