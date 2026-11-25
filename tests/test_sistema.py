"""Test delle differenze tra sistemi operativi (senza aprire finestre)."""
import importlib
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gui.sistema as sistema  # noqa: E402


def load_as(platform):
    """Ricarica il modulo come se girasse su un altro sistema operativo."""
    with mock.patch.object(sys, "platform", platform):
        return importlib.reload(sistema)


class TestSistema(unittest.TestCase):
    def tearDown(self):
        importlib.reload(sistema)

    def test_wheel_all_systems(self):
        s = sistema
        self.assertEqual(s.wheel_step(SimpleNamespace(num=4, delta=0)), 1)     # Linux su
        self.assertEqual(s.wheel_step(SimpleNamespace(num=5, delta=0)), -1)    # Linux giù
        self.assertEqual(s.wheel_step(SimpleNamespace(num="??", delta=120)), 1)  # Windows
        self.assertEqual(s.wheel_step(SimpleNamespace(num="??", delta=-1)), -1)  # macOS (delta piccolo)

    def test_shortcuts_and_fonts(self):
        mac = load_as("darwin")
        self.assertEqual(mac.shortcut("z"), "<Command-z>")
        self.assertEqual((mac.SANS, mac.MONO), ("Helvetica Neue", "Menlo"))
        lin = load_as("linux")
        self.assertEqual(lin.shortcut("z"), "<Control-z>")
        self.assertEqual(lin.MONO, "DejaVu Sans Mono")
        win = load_as("win32")
        self.assertEqual((win.MOD_LABEL, win.SANS), ("Ctrl+", "Segoe UI"))

    def test_bind_shortcut_mac_also_ctrl(self):
        mac = load_as("darwin")
        w = mock.Mock()
        mac.bind_shortcut(w, "z", print)
        self.assertEqual([c.args[0] for c in w.bind.call_args_list], ["<Command-z>", "<Control-z>"])

    def test_open_path_per_system(self):
        for platform, cmd in (("darwin", "open"), ("linux", "xdg-open")):
            m = load_as(platform)
            with mock.patch.object(m.subprocess, "Popen") as popen:
                m.open_path(ROOT / "plugins")
            self.assertEqual(popen.call_args.args[0], [cmd, str(ROOT / "plugins")])
        win = load_as("win32")
        with mock.patch.object(win.os, "startfile", create=True) as sf:
            win.open_path(ROOT / "plugins")
        sf.assert_called_once_with(str(ROOT / "plugins"))


if __name__ == "__main__":
    unittest.main()
