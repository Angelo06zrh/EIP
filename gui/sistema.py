"""Differenze tra sistemi operativi (Windows, macOS, Linux) raccolte in un solo posto.

Il resto dell'interfaccia usa solo queste costanti e funzioni, così il programma
si comporta allo stesso modo ovunque:
  * font di sistema adatti (Segoe UI / Helvetica Neue / DejaVu Sans);
  * scorciatoie con Ctrl su Windows e Linux, con ⌘ (Command) su macOS;
  * rotella del mouse: Windows e macOS generano <MouseWheel>, Linux (Tk 8.6)
    genera <Button-4>/<Button-5>;
  * tasto destro: su macOS è <Button-2>, sugli altri sistemi <Button-3>;
  * apertura di file e cartelle con il programma predefinito.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

IS_WIN = sys.platform == "win32"
IS_MAC = sys.platform == "darwin"

if IS_WIN:
    SANS, MONO = "Segoe UI", "Consolas"
elif IS_MAC:
    SANS, MONO = "Helvetica Neue", "Menlo"
else:
    SANS, MONO = "DejaVu Sans", "DejaVu Sans Mono"

# modificatore delle scorciatoie: evento Tk e testo mostrato nei menu
MOD = "Command" if IS_MAC else "Control"
MOD_LABEL = "Cmd+" if IS_MAC else "Ctrl+"

# pulsanti "destro" (spostamento della vista): su macOS il destro è il 2; il centrale
# (rotella premuta) sposta la vista anche sugli altri sistemi
PAN_BUTTONS = (2, 3)

# eventi che aprono il menu contestuale: clic destro (su macOS è il pulsante 2,
# oppure Ctrl+clic come da convenzione Apple)
CONTEXT_EVENTS = ("<Button-2>", "<Control-Button-1>") if IS_MAC else ("<Button-3>",)


def shortcut(key: str) -> str:
    """Sequenza Tk per Ctrl/⌘ + tasto, es. shortcut("z") -> "<Control-z>" o "<Command-z>"."""
    return f"<{MOD}-{key}>"


def bind_shortcut(widget, key: str, func) -> None:
    """Collega Ctrl+tasto (Windows/Linux) o ⌘+tasto (macOS); su macOS vale anche Ctrl."""
    widget.bind(shortcut(key), func)
    if IS_MAC:
        widget.bind(f"<Control-{key}>", func)


def wheel_step(event) -> int:
    """+1 se la rotella va in su (zoom avanti), -1 se va in giù, su tutti i sistemi."""
    if getattr(event, "num", None) == 4:
        return 1
    if getattr(event, "num", None) == 5:
        return -1
    return 1 if event.delta > 0 else -1


def bind_wheel(widget, func, all_widgets: bool = False) -> None:
    """Collega la rotella del mouse a func(event) su Windows, macOS e Linux."""
    for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        if all_widgets:
            widget.bind_all(seq, func, add="+")
        else:
            widget.bind(seq, func)


def config_dir(app_name: str = "EIP") -> Path:
    """Cartella delle impostazioni dell'utente: %APPDATA%\\EIP su Windows,
    ~/Library/Application Support/EIP su macOS, $XDG_CONFIG_HOME/EIP (o ~/.config/EIP) su Linux."""
    if IS_WIN:
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    elif IS_MAC:
        base = str(Path.home() / "Library" / "Application Support")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / app_name


def open_path(path) -> None:
    """Apre un file o una cartella con il programma predefinito del sistema."""
    path = str(Path(path))
    if IS_WIN:
        os.startfile(path)                                  # noqa: S606 (solo Windows)
    elif IS_MAC:
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])
