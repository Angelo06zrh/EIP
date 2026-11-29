"""Test della sezione Video (senza interfaccia): python -m unittest tests.test_video"""
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import Pipeline, Registry, from_uint8, to_uint8  # noqa: E402
from core.imageio import OverwriteOriginalError, build_report, load_image  # noqa: E402
from core.video import (VideoCancelled, VideoReader, _fps, export_video, format_time,  # noqa: E402
                        iter_frames, save_frame)

N, W, H, FPS = 70, 64, 48, 25


def make_frame(i: int) -> np.ndarray:
    """Fotogramma RGB riconoscibile: il numero è scritto nei primi pixel; un quadrato
    si sposta fra righe pari e dispari (pettine), come in un video interlacciato."""
    rng = np.random.default_rng(i)
    img = (rng.random((H, W, 3)) * 60 + 40).astype(np.uint8)
    img[0, 0] = (i, 255 - i, 7)
    img[10:30:2, 10:20] = 230
    img[11:30:2, 20 + i % 10:30 + i % 10] = 230
    return img


def write_video(path: Path, n=N):
    w = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"FFV1"), FPS, (W, H))
    assert w.isOpened()
    for i in range(n):
        w.write(cv2.cvtColor(make_frame(i), cv2.COLOR_RGB2BGR))
    w.release()


class TestVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = Registry([ROOT / "filters", ROOT / "plugins"])
        cls.reg.load()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name) / "Università prove"         # percorso non ASCII
        cls.dir.mkdir()
        cls.src = cls.dir / "ripresa.mkv"
        write_video(cls.src)
        cls.reader = VideoReader(cls.src)

    @classmethod
    def tearDownClass(cls):
        cls.reader.close()
        cls.tmp.cleanup()

    def steps(self, **params):
        p = Pipeline(self.reg)
        p.add("deinterlace", params)
        return p.steps

    # ------------------------------------------------------------ lettura
    def test_info(self):
        info = self.reader.info
        self.assertEqual((info["frames"], info["width"], info["height"]), (N, W, H))
        self.assertAlmostEqual(info["fps"], FPS, places=3)
        self.assertEqual(len(info["sha256"]), 64)
        self.assertEqual(self.reader.time_of(0), "00:00:00.000")
        self.assertEqual(self.reader.time_of(25), "00:00:01.000")

    def test_exact_frames_in_any_order(self):
        # avanti, indietro oltre la cache (riapertura), dentro la cache, salti
        for i in (0, 1, 2, 69, 5, 68, 30, 29, 69, 0, 50, 3):
            with self.subTest(frame=i):
                np.testing.assert_array_equal(self.reader.frame(i), make_frame(i))
        with self.assertRaises(IndexError):
            self.reader.frame(N)

    def test_iter_frames(self):
        frames = list(iter_frames(self.reader.path))
        self.assertEqual(len(frames), N)
        np.testing.assert_array_equal(frames[42][1], make_frame(42))

    def test_fps_fallback_and_time_format(self):
        self.assertEqual(_fps(29.97, [0, 33.4])[0], 29.97)
        fps, source = _fps(60000.0, [i * 40.0 for i in range(72)])      # caso del file DV
        self.assertAlmostEqual(fps, 25.0)
        self.assertIn("calcolata", source)
        self.assertEqual(_fps(0.0, [0.0])[0], 25.0)
        self.assertEqual(format_time(3723.0456), "01:02:03.046")

    def test_unreadable_file(self):
        bad = self.dir / "non_video.mp4"
        bad.write_bytes(b"questo non e' un video")
        with self.assertRaises(ValueError):
            VideoReader(bad)

    # ------------------------------------------------------- esportazione
    def test_export_lossless_applies_filter_to_every_frame(self):
        dst = self.dir / "uscita.mkv"
        seen = []
        res = export_video(self.reader.info, dst, self.steps(), self.reg, progress=lambda n, t: seen.append(n))
        self.assertEqual(res["frames"], N)
        self.assertEqual(seen[-1], N)
        f = self.reg.get("deinterlace")
        out = list(iter_frames(str(dst)))
        self.assertEqual(len(out), N)
        for i in (0, 33, 69):
            expected = to_uint8(f.run(from_uint8(make_frame(i)), {}))
            np.testing.assert_array_equal(out[i][1], expected)     # FFV1: nessuna perdita
        log = json.loads(Path(res["log"]).read_text(encoding="utf-8"))
        self.assertEqual(log["video_originale"]["sha256"], self.reader.info["sha256"])
        self.assertEqual(log["uscita"]["sha256"], res["sha256"])
        self.assertEqual(log["catena"]["steps"][0]["filter"], "deinterlace")
        self.assertFalse(list(self.dir.glob("*.parziale.*")))

    def test_export_mp4_and_field_extraction(self):
        dst = self.dir / "semiquadro.mp4"
        res = export_video(self.reader.info, dst, self.steps(method="Estrai il semiquadro (metà altezza)"),
                           self.reg)
        info = VideoReader(dst).info
        self.assertEqual((info["frames"], info["height"], info["width"]), (N, H // 2, W))
        self.assertTrue(any("perdita" in n for n in res["notes"]))

    def test_export_never_overwrites_original(self):
        with self.assertRaises(OverwriteOriginalError):
            export_video(self.reader.info, self.src, self.steps(), self.reg)
        np.testing.assert_array_equal(VideoReader(self.src).frame(3), make_frame(3))

    def test_failing_filter_or_cancel_leaves_no_file(self):
        plugins = self.dir / "plugin_rotto"
        plugins.mkdir(exist_ok=True)
        (plugins / "rotto.py").write_text(
            "from core import Filter\n"
            "class Rotto(Filter):\n"
            "    id = 'rotto_video'\n"
            "    name = 'Rotto'\n"
            "    def apply(self, img):\n"
            "        raise RuntimeError('guasto')\n", encoding="utf-8")
        reg = Registry([ROOT / "filters", plugins])
        reg.load()
        p = Pipeline(reg)
        p.add("rotto_video")
        dst = self.dir / "rotto.mkv"
        with self.assertRaisesRegex(ValueError, "Fotogramma 1: RuntimeError: guasto"):
            export_video(self.reader.info, dst, p.steps, reg)
        self.assertFalse(dst.exists())
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(VideoCancelled):
            export_video(self.reader.info, dst, self.steps(), self.reg, cancel=cancel)
        self.assertFalse(dst.exists())
        self.assertFalse(list(self.dir.glob("*.parziale.*")))

    # ------------------------------------------- fotogramma e provenienza
    def test_saved_frame_carries_provenance_into_report(self):
        dst = self.dir / "fotogramma_13.png"
        res = save_frame(self.reader, 12, self.reader.frame(12), dst)
        img, info = load_image(dst)
        np.testing.assert_array_equal(to_uint8(img), make_frame(12))     # PNG senza perdita
        prov = info["provenance"]
        self.assertTrue(prov["matches"])
        self.assertEqual(prov["fotogramma"]["numero"], 13)
        self.assertEqual(prov["file"]["sha256"], res["sha256"])
        html = build_report(info, img, img, Pipeline(self.reg), self.reg)
        self.assertIn("Fotogramma n. 13 di 70", html)
        self.assertIn(self.reader.info["sha256"], html)
        self.assertIn("nessuno (fotogramma originale)", html)

    def test_filtered_frame_and_tampering(self):
        steps = self.steps()
        out = Pipeline(self.reg).process(from_uint8(self.reader.frame(5)), steps)
        dst = self.dir / "fotogramma_6_filtrato.png"
        save_frame(self.reader, 5, out, dst, steps)
        img, info = load_image(dst)
        html = build_report(info, img, img, Pipeline(self.reg), self.reg)
        self.assertIn("Deinterlacciamento", html)
        # immagine modificata dopo il salvataggio: la provenienza non deve più valere
        # imencode + tofile: su Windows cv2.imwrite non scrive nei percorsi non ASCII
        ok, buf = cv2.imencode(".png", np.zeros((H, W, 3), np.uint8))
        self.assertTrue(ok)
        buf.tofile(str(dst))
        img, info = load_image(dst)
        self.assertFalse(info["provenance"]["matches"])
        self.assertIn("non corrisponde", build_report(info, img, img, Pipeline(self.reg), self.reg))

    def test_frame_formats_and_protection(self):
        with self.assertRaises(ValueError):
            save_frame(self.reader, 0, self.reader.frame(0), self.dir / "f.jpg")
        with self.assertRaises(OverwriteOriginalError):
            save_frame(self.reader, 0, self.reader.frame(0), self.src.with_suffix(".png"),
                       protect=(str(self.src.with_suffix(".png")),))


if __name__ == "__main__":
    unittest.main()
