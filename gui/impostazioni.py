"""Impostazioni dell'utente (per ora solo «tour già visto»), in un piccolo file JSON.

Il file sta nella cartella di configurazione dell'utente (vedi sistema.config_dir),
non in quella del programma, che può essere in sola lettura o condivisa.
Un file mancante, illeggibile o danneggiato vale come «nessuna impostazione»;
un errore di scrittura viene ignorato: le impostazioni non devono mai impedire
di usare il programma.
"""
from __future__ import annotations

import json
from pathlib import Path

FILE_NAME = "impostazioni.json"


def load_settings(path: str | Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(path: str | Path, data: dict) -> bool:
    """Scrive le impostazioni; False se non è stato possibile."""
    try:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return True
    except OSError:
        return False
