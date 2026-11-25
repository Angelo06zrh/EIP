"""Test del laboratorio di steganografia: python -m unittest discover tests"""
import itertools
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import stego  # noqa: E402
from core.stego import StegoError  # noqa: E402


def natural_cover(h=240, w=320, seed=1):
    """Immagine con istogramma 'naturale' (gradiente + texture + rumore), NON uniforme:
    il rumore uniforme ha già coppie 2k/2k+1 equalizzate e ingannerebbe il chi-quadro."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    base = 40 + 120 * (xx / w) + 40 * np.sin(yy / 17.0) * np.cos(xx / 23.0)
    img = np.dstack([base, base * 0.8 + 20, base * 0.6 + 30]) + rng.normal(0, 2.0, (h, w, 3))
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    # quantizzazione "da fotocamera": favorisce i valori pari (istogramma a pettine)
    img = np.round(img / 2) * 2 + (rng.random((h, w, 3)) < 0.15)
    return np.clip(img, 0, 255).astype(np.uint8)


class TestRoundTrip(unittest.TestCase):
    def test_disk_roundtrip_all_options(self):
        cover = natural_cover()
        text = "Messaggio segreto: àèìòù ✓ " * 20
        blob = bytes(range(256)) * 10
        with tempfile.TemporaryDirectory() as d:
            for method, bits, randomize, encrypt, ext, as_file in itertools.product(
                    stego.METHODS, (1, 2), (False, True), (False, True), (".png", ".bmp", ".tif"),
                    (False, True)):
                if method == stego.METHODS[1] and bits == 2:
                    continue
                with self.subTest(method=method, bits=bits, rnd=randomize, enc=encrypt, ext=ext):
                    payload = blob if as_file else text.encode()
                    pw = "pàssword!" if (randomize or encrypt) else ""
                    out, rep = stego.embed(cover, payload, name="dati.bin" if as_file else "",
                                           is_file=as_file, password=pw, randomize=randomize,
                                           encrypt=encrypt, method=method, bits=bits, rng_seed=3)
                    path = Path(d, f"stego_città{ext}")
                    stego.save_uint8(out, path)
                    back, _ = stego.load_uint8(path)
                    np.testing.assert_array_equal(back, out)
                    res = stego.extract(back, pw)
                    self.assertEqual(res.payload, payload)
                    self.assertEqual(res.is_file, as_file)
                    self.assertEqual((res.randomized, res.encrypted, res.bits),
                                     (randomize, encrypt, bits))
                    self.assertGreater(rep.psnr, 40)
                    if method == stego.METHODS[1]:
                        self.assertLessEqual(np.abs(out.astype(int) - cover).max(), 1)

    def test_wrong_password_and_clean_image(self):
        cover = natural_cover()
        out, _ = stego.embed(cover, b"ciao", password="giusta", randomize=True, encrypt=True)
        with self.assertRaises(StegoError):
            stego.extract(out, "sbagliata")
        with self.assertRaises(StegoError):
            stego.extract(out, "")
        with self.assertRaises(StegoError):
            stego.extract(cover, "")
        with self.assertRaises(StegoError):
            stego.extract(cover, "qualcosa")

    def test_capacity_and_lossy_refused(self):
        cover = natural_cover(20, 20)
        cap = stego.capacity_bytes(cover.shape, 1)
        stego.embed(cover, b"x" * cap)                        # esattamente la capacità: ok
        with self.assertRaises(StegoError):
            stego.embed(cover, b"x" * (cap + 1))
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(StegoError):
                stego.save_uint8(cover, Path(d, "a.jpg"))

    def test_jpeg_destroys_message(self):
        cover = natural_cover()
        out, _ = stego.embed(cover, b"messaggio" * 50)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with self.assertRaises(StegoError):
            stego.extract(cv2.imdecode(buf, cv2.IMREAD_COLOR), "")

    def test_password_order_is_reproducible(self):
        # la permutazione deve dipendere solo dalla password (RandomState è congelato)
        a = stego._pixel_order(1000, "abc", True)
        b = stego._pixel_order(1000, "abc", True)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a[:5].tolist(), stego._pixel_order(1000, "abc", True)[:5].tolist())
        self.assertFalse(np.array_equal(a, stego._pixel_order(1000, "abd", True)))
        # valori fissati: se cambiassero, i messaggi già nascosti non sarebbero più leggibili
        self.assertEqual(a[:8].tolist(), [970, 646, 101, 304, 842, 993, 848, 189])


class TestDetector(unittest.TestCase):
    """Validazione dell'attacco chi-quadro su copertine realistiche (non rumore uniforme)."""

    @staticmethod
    def jpeg_like_cover():
        img = natural_cover(400, 400)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)        # come una foto JPEG decodificata

    def test_chi_square_behaviour(self):
        for cover in (natural_cover(400, 400), self.jpeg_like_cover()):
            fr, p = stego.chi_square_scan(cover)
            self.assertEqual(stego.chi_square_estimate(fr, p, cover.size), 0.0, "pulita: nessun rilevamento")

            half = stego.capacity_bytes(cover.shape) // 2
            payload = np.random.default_rng(0).integers(0, 256, half, dtype=np.uint8).tobytes()
            seq, _ = stego.embed(cover, payload)
            fr, p = stego.chi_square_scan(seq)
            est = stego.chi_square_estimate(fr, p, cover.size)
            self.assertGreaterEqual(est, 45, "sequenziale al 50%: rilevato")
            self.assertLess(p[-1], 0.5, "oltre il messaggio il segnale si diluisce")

            match, _ = stego.embed(cover, payload, method=stego.METHODS[1], rng_seed=1)
            fr, p = stego.chi_square_scan(match)
            self.assertEqual(stego.chi_square_estimate(fr, p, cover.size), 0.0, "LSB matching: non rilevato")

    def test_short_and_small_cases(self):
        cover = self.jpeg_like_cover()
        out, _ = stego.embed(cover, "messaggio corto".encode())
        fr, p = stego.chi_square_scan(out)
        self.assertEqual(stego.chi_square_estimate(fr, p, out.size), 0.0)   # limite noto
        small = natural_cover(100, 100)
        full = np.random.default_rng(0).integers(0, 256, stego.capacity_bytes(small.shape), dtype=np.uint8)
        out, _ = stego.embed(small, full.tobytes())
        fr, p = stego.chi_square_scan(out)
        self.assertGreater(stego.chi_square_estimate(fr, p, out.size), 80)
        fr, p = stego.chi_square_scan(small)
        self.assertEqual(stego.chi_square_estimate(fr, p, small.size), 0.0)
        tiny = natural_cover(20, 20)
        fr, p = stego.chi_square_scan(tiny)
        self.assertTrue(np.isnan(stego.chi_square_estimate(fr, p, tiny.size)))

    def test_bit_plane(self):
        img = np.zeros((4, 4, 3), np.uint8)
        img[0, 0] = [1, 2, 3]
        self.assertEqual(stego.bit_plane(img, "R", 0)[0, 0, 0], 255)
        self.assertEqual(stego.bit_plane(img, "G", 0)[0, 0, 0], 0)
        self.assertEqual(stego.bit_plane(img, "G", 1)[0, 0, 0], 255)
        self.assertEqual(stego.bit_plane(img, "RGB", 0)[0, 0].tolist(), [255, 0, 255])


if __name__ == "__main__":
    unittest.main()
